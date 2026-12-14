"""
The engine: runs the agents of a compiled protocol on a task, step by step (SPEC §4.2).

It reaches the task only through the Task interface (framework/tasks/base.py), so nothing here depends on a
particular game or environment.
"""

import asyncio
import hashlib
import json
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Callable

import numpy as np

from framework import provenance
from framework.agents import persona_host
from framework.agents.backends.base import Sampling, SteerRequest
from framework.agents.parse import ParseError, output_parts
from framework.agents.persona_host import PersonaHost
from framework.agents.prompt import Prompt, View, render
from framework.comm import summary
from framework.comm.bus import MessageBus
from framework.comm.compiler import ProtocolConfig, compile_protocol
from framework.comm.message import AgentId, Message, MessageDraft, covers
from framework.engine.config import ROOT, EngineConfig, RunConfig
from framework.engine.budget import BudgetEnforcer, reference_usage
from framework.engine.usage import Usage
from framework.log import EventLog
from framework.tasks.base import Task
from framework.tasks.registry import build_task, message_types

AUTHORED = ("message", "task", "verdict")


@dataclass
class Attempt:
    """One LLM call of a turn"""
    attempt: int
    prompt: str
    prompt_tokens: int
    # references of the entries removed cause of context guard
    truncated: list[str]
    answer: str
    reasoning: str | None
    # the action the task read from the answer, None if there is none
    action: Any
    message: str | None
    error: str | None
    completion_tokens: int
    elapsed_s: float


@dataclass
class Turn:
    """What one agent did in one step"""
    t: int
    tick: int
    agent: AgentId
    role: str
    # Messages delivered to the agent at the beginning of the turn
    inbox: list[Message] = field(default_factory=list)
    # List of the attempts
    attempts: list[Attempt] = field(default_factory=list)
    # Status can be:
    # "acted": produced a valid action
    # "no_valid_answer": all attempts used up without a valid answer
    # "failed": the backend raised an exception
    # "budget": a call was refused because it could exceed a budget cap; the run ends after this step
    status: str = "no_valid_answer"
    action: Any = None
    message: str | None = None
    reasoning: str | None = None
    # This is the final result from the task's step
    result: Any = None
    # ids of the published messages
    published: list[str] = field(default_factory=list)


def call_seed(seed: int, replicate: int, agent: AgentId, step: int, attempt: int) -> int:
    """A reproducible sampling seed per call"""
    key = f"{seed}/{replicate}/{agent}/{step}/{attempt}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:4], "big") >> 1


def task_seed(cfg: RunConfig) -> int:
    """The task's own random stream for this seed and replicate"""
    return int(np.random.SeedSequence([cfg.run.seed, cfg.run.replicate]).generate_state(1)[0])


def make_backend(cfg: EngineConfig, task: Task):
    # loads the model; the mock answers at random in the task's format, "mock_norepeat" without repeating a tried action
    if cfg.agent_models is not None:
        # a mixed team: each model loaded once
        from framework.agents.backends.team import TeamBackend
        loaded = {}
        for m in cfg.agent_models:
            if (m.model, m.revision) not in loaded:
                member = cfg.model_copy(update={"model": m.model, "revision": m.revision, "agent_models": None})
                loaded[(m.model, m.revision)] = make_backend(member, task)
        return TeamBackend([loaded[(m.model, m.revision)] for m in cfg.agent_models])
    if cfg.backend == "mock":
        from framework.agents.backends.mock import MockBackend
        repeats = cfg.model != "mock_norepeat"
        return MockBackend(lambda prompt, sampling: task.mock_answer(prompt, sampling, repeats), cfg.model or "mock")
    if not cfg.model:
        raise ValueError(f"engine.backend {cfg.backend!r} needs engine.model")
    from framework.agents.backends.hf_local import HFLocalBackend
    return HFLocalBackend(cfg.model, revision=cfg.revision, confidence=cfg.log_confidence)


def make_summarizer(cfg: RunConfig, agents_backend):
    """The backend of the summarizer named in the config (None without one), it shares the agents' backend when it
    names the same backend and model"""
    s = cfg.summarizer
    if s is None:
        return None
    if s.backend == "mock":
        from framework.agents.backends.mock import MockBackend
        return MockBackend(summary.mock_summary)
    if not s.model:
        raise ValueError(f"summarizer.backend {s.backend!r} needs summarizer.model")
    if (s.backend, s.model, s.revision) == (cfg.engine.backend, cfg.engine.model, cfg.engine.revision):
        return agents_backend
    from framework.agents.backends.hf_local import HFLocalBackend
    return HFLocalBackend(s.model, revision=s.revision)


def prompt_tokens(backend, prompt: Prompt, reasoning: bool) -> int:
    """The prompt's tokens, with the backend's tokenizer and the chat template the call will use if it has them"""
    if hasattr(backend, "count_tokens"):
        return backend.count_tokens(prompt, reasoning)
    return len(render(prompt)) // 4 + 1


class Engine:
    def __init__(self, cfg: RunConfig, task: Task, backend, out_dir: Path,
                 listener: Callable[[Turn], None] | None = None,
                 stream: Callable[[AgentId, int, int, str | None], None] | None = None,
                 summarizer=None) -> None:
        self.cfg = cfg
        self.task = task
        self.backend = backend
        self.listener = listener
        # Display only (never logged, never read back by the run): stream(agent, step, attempt, text) with the raw
        # text generated so far, "" when a call starts and None when it ends
        self.stream = stream
        protocol = cfg.resolved_protocol()
        # the communication graph
        self.structure, self.phases = compile_protocol(protocol, message_types(cfg.task.name))
        # form summary: the model that writes the summaries, and its versioned prompt
        summarized = sorted(name for name, rule in self.structure.channels.items() if rule.form == "summary")
        if summarized and cfg.summarizer is None:
            raise ValueError(f"channels {summarized} have form summary: the run config needs a summarizer section")
        if (cfg.summarizer is None) != (summarizer is None):
            raise ValueError("the summarizer backend must be given exactly when the run config has a summarizer")
        self.summarizer = summarizer
        self.summary_template = summary.SummaryTemplate() if summarizer is not None else None
        # a summary call raised: the run ends after this step, as for an agent's call
        self.channel_failed = False
        self.agents = sorted(self.structure.agents)
        # the backend of each agent: the run's backend, or in a mixed team the agent's own model
        self.agent_backends = {a: backend.for_agent(i) if hasattr(backend, "for_agent") else backend
                               for i, a in enumerate(self.agents)}
        # for each agent, which observation fields its role can see
        self.fields = {a: self.visible_fields(protocol, a) for a in self.agents}
        # one environment instance per agent, inside the task
        self.task.reset(task_seed(cfg), self.agents)
        # cumulative social memory
        self.memory: dict[AgentId, list[Message]] = {a: [] for a in self.agents}
        # which social prompt sections the agent gets (fixed for the whole run from the compiled structure)
        self.blocks = {a: {block for block, _, types in task.social_blocks if any(self.can_receive(a, t) for t in types)}
                       for a in self.agents}
        # whether the agent's prompt asks it to write a message: only if something it writes would reach a receiver
        self.slot = {a: any(self.structure.receivers(MessageDraft(a, t, {})) for t in AUTHORED) for a in self.agents}
        # role -> (file, text) of its persona, rendered after the rules for every agent of the role
        self.personas = self.load_personas(cfg)
        # agent -> (file, text) of its own persona (cfg.agent_personas), in place of its role's
        files = cfg.agent_personas or ()
        self.agent_personas = {a: (files[i % len(files)], (ROOT / files[i % len(files)]).read_text(encoding="utf-8"))
                               for i, a in enumerate(self.agents)} if files else {}
        self.sampling = Sampling(**cfg.sampling.model_dump(exclude={"agent_temperatures", "sweep_temperatures"}))
        # each agent samples at its own temperature (logged in the metadata and in every call)
        temperatures = cfg.sampling.agent_temperatures
        self.temperatures = {} if temperatures is None else {a: temperatures[i % len(temperatures)]
                                                              for i, a in enumerate(self.agents)}
        if cfg.steering is not None and cfg.steering.source != "noise" and not hasattr(task, "actions"):
            raise ValueError(f"steering source {cfg.steering.source!r} needs a task that lists its actions")
        if cfg.steering is not None and cfg.steering.via == "text" and not hasattr(task, "steer_text"):
            raise ValueError("steering via text needs a task that writes the line (steer_text)")
        self.usage = Usage()
        caps, budget_info = resolve_budget(cfg)
        self.budget = BudgetEnforcer(caps, self.usage, cfg.budget.step_reserve)
        # the counter of the matched cap that the agents see instead of their remaining rounds, if any
        self.shown_budget = cfg.budget.match.unit if cfg.budget.match and cfg.budget.show_matched_budget else None
        # the cap that refused a call during the current step
        self.budget_stop: str | None = None
        # baseline B5: every agent's turns accumulate in one shared conversation
        self.host = PersonaHost(self.host_limit(backend)) if cfg.engine.persona_host else None
        self.t = 0
        self.tick = 0
        self.ended_by: str | None = None
        self.turns: list[Turn] = []

        out_dir.mkdir(parents=True, exist_ok=True)
        self.out_dir = out_dir
        self.meta = {
            "run_id": out_dir.name,
            "config": cfg.model_dump(mode="json"),
            "protocol": protocol.model_dump(mode="json", by_alias=True),
            "agents": dict(self.structure.agents),
            "message_types": {name: sorted(fields) for name, fields in sorted(self.structure.types.items())},
            "phases": self.phases,
            "visible_fields": {a: sorted(f) for a, f in self.fields.items()},
            "social_blocks": {a: sorted(b) for a, b in self.blocks.items()},
            "message_slot": self.slot,
            "personas": {role: {"file": file, "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}
                         for role, (file, text) in sorted(self.personas.items())},
            "agent_personas": {a: {"file": file, "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}
                               for a, (file, text) in self.agent_personas.items()} or None,
            **task.metadata(),
            "sampling": asdict(self.sampling),
            "agent_temperatures": self.temperatures,
            "engine": backend.engine_info(),
            "agent_models": ({a: b.engine_info().get("model_id") for a, b in self.agent_backends.items()}
                             if hasattr(backend, "for_agent") else None),
            "summarizer": self.summarizer_info(),
            "prompt_token_count": ("backend" if all(hasattr(b, "count_tokens") for b in self.agent_backends.values())
                                   else "approx_chars_div_4"),
            "budget": budget_info,
            "shared_context": self.host is not None,
            "persona_host": None if self.host is None else {"context_limit": self.host.limit,
                                                            "templates_sha256": persona_host.templates_hash()},
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            # code, libraries and hardware the run happened on
            "environment": provenance.environment(),
        }
        
        # Start logging
        (out_dir / "meta.json").write_text(json.dumps(self.meta, indent=2), encoding="utf-8")
        self.log = EventLog(out_dir / "events.jsonl", run_id=out_dir.name)
        self.bus = MessageBus(self.structure, self.log)
        self.log.write("engine", "run_started", t=0, tick=0, **self.meta)
        self.log.write("structure", "snapshot", t=0, tick=0, **self.structure.snapshot())

    def visible_fields(self, protocol: ProtocolConfig, agent: AgentId) -> frozenset[str]:
        # reads the role's visible_fields from the protocol
        fields = protocol.roles[self.structure.agents[agent]].visible_fields
        if fields is None:
            return frozenset(self.task.fields)
        if unknown := set(fields) - set(self.task.fields):
            raise ValueError(f"unknown visible_fields {sorted(unknown)}; the task has {list(self.task.fields)}")
        return frozenset(fields)

    def can_receive(self, agent: AgentId, msg_type: str) -> bool:
        # true if any other agent publishing that type would reach agent
        return any(agent in self.structure.receivers(MessageDraft(sender, msg_type, {}))
                   for sender in self.agents if sender != agent)

    def shares(self, agent: AgentId, msg_type: str) -> bool:
        #  whether the agent's role may publish that type
        return any(covers(t, msg_type) for t in self.structure.shares.get(self.structure.agents[agent], ()))

    def view(self, agent: AgentId) -> View:
        # builds the View object that the prompt builder consumes: the observation filtered by the agent's role
        observation = {name: value for name, value in self.task.observe(agent).items() if name in self.fields[agent]}
        if self.shown_budget is not None:
            # the step limit is only a safety cap here: show what really bounds the agent
            observation.pop("steps_left", None)
            observation["budget_left"] = (self.budget.remaining(self.shown_budget), self.shown_budget)
        social = {block: [m for m in self.memory[agent] if m.type in types]
                  for block, _, types in self.task.social_blocks if block in self.blocks[agent]}
        persona = self.agent_personas.get(agent) or self.personas.get(self.structure.agents[agent])
        return View(observation, social, self.slot[agent], persona)

    def load_personas(self, cfg: RunConfig) -> dict[str, tuple[str, str]]:
        """Reads the persona file of each role named in the run config"""
        roles = set(self.structure.agents.values())
        if unknown := set(cfg.personas) - roles:
            raise ValueError(f"personas name roles the protocol does not have: {sorted(unknown)}; "
                             f"its roles are {sorted(roles)}")
        return {role: (file, (ROOT / file).read_text(encoding="utf-8")) for role, file in cfg.personas.items()}

    def summarizer_info(self) -> dict | None:
        """The summarizer's model, sampling and template, for the run metadata"""
        if self.summarizer is None:
            return None
        return {
            "engine": self.summarizer.engine_info(),
            "shares_agents_backend": self.summarizer is self.backend,
            "sampling": asdict(summary.sampling(self.cfg.summarizer.max_tokens)),
            "template": {"file": self.summary_template.path.relative_to(ROOT).as_posix(),
                         "sha256": self.summary_template.sha256},
        }

    def count_tokens(self, prompt: Prompt, agent: AgentId | None = None) -> int:
        backend = self.backend if agent is None else self.agent_backends[agent]
        return prompt_tokens(backend, prompt, self.sampling.reasoning)

    def host_limit(self, backend) -> int:
        """The shared conversation may hold as much as all agents' prompts together, within the model's window"""
        limit = len(self.agents) * self.cfg.context.max_prompt_tokens
        window = backend.engine_info().get("context_window")
        return min(limit, window - self.cfg.sampling.max_tokens) if window else limit

    def hosted_prompt(self, agent: AgentId, prompt: Prompt, t: int, tick: int) -> tuple[Prompt, int, list[str]]:
        """The agent's prompt inside the shared conversation (B5), the oldest turns dropped to fit the host's limit"""
        prompt, tokens, removed = self.host.compose(agent, prompt, self.count_tokens)
        if removed:
            self.log.write("agent", "truncation_event", t=t, tick=tick, agent=agent, removed=removed, tokens=tokens,
                           shared_context=True)
        if tokens > self.host.limit:
            self.log.write("agent", "prompt_over_limit", t=t, tick=tick, agent=agent, tokens=tokens,
                           limit=self.host.limit, shared_context=True)
        return prompt, tokens, removed

    def guarded_prompt(self, agent: AgentId, error: str | None, t: int, tick: int,
                       steer_text: str | None = None) -> tuple[Prompt, int, list[str]]:
        """Build the prompt, count the tokens, and if it's over max_prompt_tokens, call drop_oldest(view) and rebuild"""
        view = self.view(agent)
        view.steer_text = steer_text
        removed: list[str] = []
        limit = self.cfg.context.max_prompt_tokens
        while True:
            prompt = self.task.build_prompt(view, error)
            tokens = self.count_tokens(prompt, agent)
            if tokens <= limit:
                break
            ref = drop_oldest(view, self.task)
            if ref is None:
                self.log.write("agent", "prompt_over_limit", t=t, tick=tick, agent=agent, tokens=tokens, limit=limit)
                break
            removed.append(ref)
        if removed:
            self.log.write("agent", "truncation_event", t=t, tick=tick, agent=agent, removed=removed, tokens=tokens)
        return prompt, tokens, removed

    async def run_agent(self, agent: AgentId, t: int, tick: int, slots: asyncio.Semaphore) -> Turn:
        turn =Turn(t, tick, agent, self.structure.agents[agent])
        
        # append every pending/valid message to agents
        turn.inbox = self.bus.deliver(agent, tick)
        self.memory[agent] += turn.inbox

        # the same steering for every attempt of the turn
        steer = self.steer_request(agent, t, turn.inbox)
        # via text the request is a line of the prompt, not a vector
        steer_text = steer.text if steer is not None else None
        steer_kw = {"steer": steer} if steer is not None and steer_text is None else {}
        error = None
        parse_failures = 0
        for attempt in range(self.cfg.retries.max_attempts):
            # Build the guarded prompt
            prompt, tokens, removed = self.guarded_prompt(agent, error, t, tick, steer_text)
            if self.host is not None:
                prompt, tokens, dropped = self.hosted_prompt(agent, prompt, t, tick)
                removed = removed + dropped

            # set the new seed and generate
            sampling = replace(self.sampling, seed=call_seed(self.cfg.run.seed, self.cfg.run.replicate, agent, t, attempt),
                               temperature=self.temperatures.get(agent, self.sampling.temperature))
            if (cap := self.budget.reserve(tokens, sampling.max_tokens)) is not None:
                turn.status = "budget"
                self.budget_stop = cap
                self.log.write("engine", "call_refused", t=t, tick=tick, agent=agent, attempt=attempt, cap=cap,
                               counted_prompt_tokens=tokens, max_tokens=sampling.max_tokens,
                               usage=self.usage.report())
                break
            try:
                async with slots:
                    if self.stream:
                        self.stream(agent, t, attempt, "")
                        completion = await self.agent_backends[agent].generate(
                            prompt, sampling, on_text=lambda text: self.stream(agent, t, attempt, text), **steer_kw)
                    else:
                        completion = await self.agent_backends[agent].generate(prompt, sampling, **steer_kw)
            except Exception as e:
                self.budget.release(tokens, sampling.max_tokens)
                turn.status = "failed"
                self.log.write("agent", "llm_failed", t=t, tick=tick, agent=agent, attempt=attempt, error=repr(e))
                break
            finally:
                if self.stream:
                    self.stream(agent, t, attempt, None)
            self.budget.settle(tokens, sampling.max_tokens, completion.prompt_tokens, completion.generated_tokens)
            if self.host is not None:
                self.host.record(completion.text)

            # Split the output in different parts
            parts = output_parts(completion.text, self.task.answer_labels)
            reasoning = completion.reasoning or parts.get("reasoning") or None
            message = (parts.get("message") or None) if self.slot[agent] else None
            action, error = None, None
            try:
                action = self.task.parse(agent, completion.text)
                error = self.task.check(agent, action)
            except ParseError as e:
                error = str(e)
                parse_failures += 1
                if completion.finish_reason == "length":
                    error += " Your answer was cut off: keep it shorter."

            turn.attempts.append(Attempt(attempt, render(prompt), tokens, removed, completion.text, reasoning,
                                         action, message, error, completion.generated_tokens, completion.elapsed_s))
            self.log.write(
                "agent", "llm_call", t=t, tick=tick, agent=agent, attempt=attempt,
                prompt=render(prompt),
                segments=[{"source": s.source, "ref": s.ref, "chars": len(s.text), "chat_role": s.chat_role}
                          for s in prompt],
                counted_prompt_tokens=tokens, truncated=removed,
                inbox=[m.id for m in turn.inbox] if attempt == 0 else [],
                sampling=asdict(sampling), completion=asdict(completion),
                parts=parts, action=action, error=error,
                usage=self.usage.report(),
                **({"steering": steer_record(steer)} if self.cfg.steering is not None else {}),
            )
            if error is None:
                turn.status, turn.action, turn.message, turn.reasoning = "acted", action, message, reasoning
                break
            if parse_failures >= self.cfg.retries.max_parse_attempts:
                break
        if turn.status == "no_valid_answer" and self.cfg.engine.publish_on_no_op:
            # no answer had a usable action: keep the last message written, apply() still sends it
            turn.message = next((a.message for a in reversed(turn.attempts) if a.message), None)
        return turn

    def steer_request(self, agent: AgentId, t: int, inbox: list[Message]) -> SteerRequest | None:
        """What the agent's calls of round t are steered with (cfg.steering), None when its source gives nothing"""
        s = self.cfg.steering
        if s is None:
            return None
        if s.redraw == "team":
            # one direction for the team and every replicate: the agents sample one perturbed model
            seed = call_seed(self.cfg.run.seed, 0, f"steer:team{s.direction}", 0, 0)
        else:
            seed = call_seed(self.cfg.run.seed, self.cfg.run.replicate, f"steer:{agent}",
                             0 if s.source == "noise" and s.redraw == "agent" else t, 0)
        if s.source == "noise":
            return SteerRequest(s.layer, s.alpha, random=True, seed=seed)
        if s.source == "reminder":
            # the line without content, on the turns a teammates' line could be on (round 1 on)
            return SteerRequest(s.layer, s.alpha, [], [], s.sign, seed=seed,
                                text=self.task.steer_text([], s.sign, s.source)) if t > 0 else None
        if s.source in ("mates_actions", "mates_failed"):
            actions = [turn.action for turn in self.turns if turn.t == t - 1 and turn.agent != agent
                       and turn.action is not None and (s.source == "mates_actions" or self.task.failed(turn.result))]
        elif s.source == "own_actions":
            actions = [turn.action for turn in self.turns if turn.t < t and turn.agent == agent
                       and turn.action is not None]
        elif s.source == "told":
            actions = [a for m in inbox if m.type == "message"
                       for a in self.task.named_actions(agent, m.payload.get("text", ""))]
        else:
            actions = self.task.mate_note_actions(agent)
        space = self.task.actions(agent)
        toward = sorted({self.task.canonical(a) for a in actions} & set(space))
        if not toward:
            return None
        line = self.task.action_line
        if s.via == "text":
            return SteerRequest(s.layer, s.alpha, [line(a) for a in toward], [], s.sign, seed=seed,
                                text=self.task.steer_text(toward, s.sign, s.source))
        return SteerRequest(s.layer, s.alpha, [line(a) for a in toward], [line(a) for a in space], s.sign,
                            random=s.control == "random", seed=seed)

    def apply(self, turn: Turn) -> None:
        """Steps the agent's environment and publishes its outcome and shared parts"""
        agent = turn.agent

        # the backend failed or the budget refused the call: nothing happened in the environment
        if turn.status in ("failed", "budget"):
            return
        if turn.action is None:
            self.task.no_op(agent)
            self.log.write("task", "no_op", t=turn.t, tick=turn.tick, agent=agent)
            # set only with engine.publish_on_no_op
            if turn.message:
                self.publish(turn, [MessageDraft(agent, t, {"text": turn.message}) for t in AUTHORED
                                    if self.shares(agent, t)])
            return

        # step the agent's environment + logs
        result = self.task.step(agent, turn.action)
        turn.result = result
        self.log.write("task", "env_step", t=turn.t, tick=turn.tick, agent=agent,
                       **self.task.step_record(agent, result))
        outcome = self.task.outcome_message(agent, turn.action, result)
        drafts = [outcome] if outcome is not None else []
        if turn.message:
            drafts += [MessageDraft(agent, t, {"text": turn.message}) for t in AUTHORED if self.shares(agent, t)]
        if turn.reasoning and self.shares(agent, "reasoning"):
            drafts.append(MessageDraft(agent, "reasoning", {"text": turn.reasoning}))
        self.publish(turn, drafts)

    def publish(self, turn: Turn, drafts: list[MessageDraft]) -> None:
        for draft in drafts:
            if (message := self.bus.publish(draft, turn.tick)) is not None:
                turn.published.append(message.id)

    async def summarize_pending(self, t: int, tick: int, slots: asyncio.Semaphore) -> None:
        """Writes the summary of every message the bus holds for form summary (one call per message, concurrently),
        then hands them to the bus in publication order"""
        pending = [message for message, _, _ in self.bus.pending.values()]
        if not pending:
            return
        texts = await asyncio.gather(*(self.summarize(message, t, tick, slots) for message in pending))
        for message, text in zip(pending, texts):
            self.bus.summarized(message.id, text, tick)

    def summary_prompt(self, message: Message, t: int, tick: int) -> tuple[Prompt, int, int]:
        """The summarizer's prompt for one message, its count, and how many characters were cut from the end of the
        message's text to fit max_prompt_tokens (logged)"""
        limit = self.cfg.context.max_prompt_tokens
        text = message.payload["text"]
        while True:
            prompt = self.summary_template.prompt(message, text)
            tokens = prompt_tokens(self.summarizer, prompt, summary.REASONING)
            if tokens <= limit or not text:
                break
            text = summary.shortened(text, tokens, limit)
        cut = len(message.payload["text"]) - len(text)
        if cut:
            self.log.write("channels", "truncation_event", t=t, tick=tick, message=message.id, removed_chars=cut,
                           tokens=tokens)
        if tokens > limit:
            self.log.write("channels", "prompt_over_limit", t=t, tick=tick, message=message.id, tokens=tokens,
                           limit=limit)
        return prompt, tokens, cut

    async def summarize(self, message: Message, t: int, tick: int, slots: asyncio.Semaphore) -> str | None:
        """The summary of one message, charged to the channels budget line; None (logged) if the call was refused or
        failed, and the bus then drops the message rather than deliver it whole"""
        if self.summarizer is None:
            self.log.write("channels", "no_summarizer", t=t, tick=tick, message=message.id)
            return None
        prompt, tokens, cut = self.summary_prompt(message, t, tick)
        max_tokens = self.cfg.summarizer.max_tokens
        sampling = summary.sampling(max_tokens, call_seed(self.cfg.run.seed, self.cfg.run.replicate,
                                                          f"summary:{message.id}", t, 0))
        if (cap := self.budget.reserve(tokens, max_tokens)) is not None:
            self.budget_stop = cap
            self.log.write("engine", "call_refused", t=t, tick=tick, line="channels", message=message.id, cap=cap,
                           counted_prompt_tokens=tokens, max_tokens=max_tokens, usage=self.usage.report())
            return None
        try:
            async with slots:
                completion = await self.summarizer.generate(prompt, sampling)
        except Exception as e:
            self.budget.release(tokens, max_tokens)
            self.channel_failed = True
            self.log.write("channels", "channel_call_failed", t=t, tick=tick, message=message.id, error=repr(e))
            return None
        self.budget.settle(tokens, max_tokens, completion.prompt_tokens, completion.generated_tokens, "channels")
        self.log.write(
            "channels", "channel_call", t=t, tick=tick, form="summary", message=message.id, sender=message.sender,
            prompt=render(prompt),
            segments=[{"source": s.source, "ref": s.ref, "chars": len(s.text), "chat_role": s.chat_role}
                      for s in prompt],
            counted_prompt_tokens=tokens, truncated_chars=cut,
            sampling=asdict(sampling), completion=asdict(completion), usage=self.usage.report(),
        )
        return completion.text

    @property
    def done(self) -> bool:
        return self.ended_by is not None

    async def step(self) -> list[Turn]:
        if self.done:
            return []
        if (cap := self.budget.before_step(self.t)) is not None:
            self.end(f"budget:{cap}")
            return []
        t, turns = self.t, []
        slots = asyncio.Semaphore(self.cfg.engine.max_concurrency)
        try:
            for phase in self.phases:
                tick = self.tick
                active = [a for a in phase if not self.task.agent_done(a)]
                if self.host is None:
                    outputs = await asyncio.gather(*(self.run_agent(a, t, tick, slots) for a in active))
                else:
                    # one shared conversation: the agents of a phase take their turns one after another
                    outputs = [await self.run_agent(a, t, tick, slots) for a in active]
                for turn in sorted(outputs, key=lambda turn: turn.agent):
                    self.apply(turn)
                    self.turns.append(turn)
                    turns.append(turn)
                    if self.listener:
                        self.listener(turn)
                await self.summarize_pending(t, tick, slots)
                self.tick += 1
                if self.budget_stop is not None:
                    break
            self.log.write("structure", "snapshot", t=t, tick=self.tick - 1, **self.structure.snapshot())
            self.t += 1
            self.budget.end_step()
        except Exception as e:
            self.log.write("engine", "run_failed", t=t, tick=self.tick, error=repr(e))
            self.end("error")
            raise
        statuses = {turn.status for turn in turns}
        if "failed" in statuses or self.channel_failed:
            self.end("backend_error")
        elif self.budget_stop is not None:
            self.end(f"budget:{self.budget_stop}")
        elif (reason := self.task.end_reason()) is not None:
            self.end(reason)
        return turns

    async def run(self) -> dict:
        while not self.done:
            await self.step()
        return self.summary()

    def end(self, reason: str) -> None:
        """Ends the run once: writes the summary, the run_ended event and closes the log"""
        if self.done:
            return
        self.ended_by = reason
        summary = self.summary()
        (self.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        self.log.write("engine", "run_ended", t=self.t, tick=self.tick, **summary)
        self.log.close()

    def summary(self) -> dict:
        """Final answers: the task's results for each agent and the team, with the engine's own counts"""
        results = self.task.summary()
        agents = {a: {"role": self.structure.agents[a], **results["agents"][a],
                      "no_valid_answers": sum(turn.agent == a and turn.status == "no_valid_answer"
                                              for turn in self.turns)}
                  for a in self.agents}
        return {
            "ended_by": self.ended_by,
            "steps": self.t,
            **results,
            "agents": agents,
            "usage": self.usage.report(),
        }

    def state(self) -> dict:
        """A plain copy of the current state, safe to hand to another thread"""
        return {
            "t": self.t, "tick": self.tick, "ended_by": self.ended_by, "usage": self.usage.report(),
            "agents": {a: {"role": self.structure.agents[a], **self.task.state(a)} for a in self.agents},
        }


def steer_record(steer: SteerRequest | None) -> dict | None:
    """A call's steering as logged: the lines steered toward or away from, not the whole reference list"""
    if steer is None:
        return None
    return {"layer": steer.layer, "alpha": steer.alpha, "sign": steer.sign, "random": steer.random,
            "toward": steer.toward, "reference": len(steer.reference), "seed": steer.seed,
            **({"text": steer.text} if steer.text is not None else {})}


def drop_oldest(view: View, task: Task) -> str | None:
    """Removes the oldest removable history entry: delivered messages first, then the task's own history"""
    social = [(int(m.id[1:]), block, m) for block, messages in view.social.items() for m in messages]
    if social:
        _, block, message = min(social, key=lambda entry: entry[0])
        view.social[block].remove(message)
        return message.id
    return task.truncate(view.observation)


def resolve_budget(cfg: RunConfig) -> tuple[dict, dict]:
    """The run's caps, and their record for the run metadata. A matched cap is read from the reference run with the
    same seed and replicate (baseline B2)"""
    budget = cfg.budget
    caps = {name: getattr(budget, name)
            for name in ("total_tokens", "completion_tokens", "calls", "steps", "wall_clock_s")}
    info = {"caps": caps, "step_reserve": dict(budget.step_reserve), "match": None}
    if budget.match is not None:
        run_dir = ROOT / budget.match.reference / f"seed{cfg.run.seed}_rep{cfg.run.replicate}"
        caps[budget.match.unit] = reference_usage(run_dir, budget.match.unit)
        info["match"] = {"run_dir": str(run_dir), "unit": budget.match.unit, "reference_usage": caps[budget.match.unit]}
    return caps, info


def default_out_dir(cfg: RunConfig) -> Path:
    """runs/<name>/<version>/seed<seed>_rep<replicate>: every version of a run in one folder"""
    return ROOT / "runs" / cfg.run.name / (cfg.run.baseline or "base") / f"seed{cfg.run.seed}_rep{cfg.run.replicate}"


def create_engine(cfg: RunConfig, out_dir: Path | None = None, listener: Callable[[Turn], None] | None = None,
                  backend=None, stream: Callable[[AgentId, int, int, str | None], None] | None = None,
                  summarizer=None) -> Engine:
    """Builds the task, the backends named in the config (unless given, e.g. reused from the previous run) and the
    engine"""
    task = build_task(cfg.task)
    backend = backend or make_backend(cfg.engine, task)
    if cfg.summarizer is None:
        summarizer = None
    elif summarizer is None:
        summarizer = make_summarizer(cfg, backend)
    return Engine(cfg, task, backend, out_dir or default_out_dir(cfg), listener, stream, summarizer)
