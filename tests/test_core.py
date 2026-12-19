"""Tests that need no screen, microphone or network: a fake device and a scripted model."""
import asyncio

import numpy as np

from skydive.agent import ConcurrentAgent
from skydive.commands import LineSplitter, parse
from skydive.executor import Executor
from skydive.frames import Frame, LatestFrame, make_thumb
from skydive.intent import IntentBus


def frame(fid, t, bright_box=None):
    img = np.zeros((1080, 1920, 4), dtype=np.uint8)
    if bright_box:
        x0, y0, x1, y1 = bright_box
        img[y0:y1, x0:x1] = 255
    return Frame(fid, t, img, make_thumb(img), 0, 0)


class FakeDevice:
    def __init__(self):
        self.ran = []

    def run(self, cmd):
        self.ran.append(cmd.raw)


class ScriptedModel:
    """Replies with fixed lines after `delay`, one chunk per character to stress the splitter."""

    def __init__(self, reply, delay=0.05):
        self.reply, self.delay, self.calls = reply, delay, []
        self.usage = {"calls": 0}

    async def stream(self, image, mime, instruction, done, frame=None):
        self.calls.append((instruction, list(done)))
        await asyncio.sleep(self.delay)
        reply = self.reply(instruction, done) if callable(self.reply) else self.reply
        for ch in reply:
            yield ch


def test_splitter_yields_lines_as_soon_as_complete():
    s = LineSplitter()
    assert s.feed("CLICK 1") == []
    assert s.feed("0 20\nTYPE hi") == ["CLICK 10 20"]
    assert s.flush() == ["TYPE hi"]


def test_parse():
    assert parse("CLICK 500 250").point == (0.25, 0.5)
    assert parse("type 'hello world'").args == ("hello world",)
    assert parse("KEY ctrl+a").args == ("ctrl+a",)
    assert parse("Sure! here you go") is None
    assert parse("CLICK the 2nd tab | 500 250").point == (0.25, 0.5)  # digits in the name are ignored


def test_intent_versions_and_corrections():
    bus = IntentBus()
    bus.update("click the", False)
    v = bus.current.version
    bus.update("click the red button", False)
    assert bus.current.version == v + 1
    bus.update("Click the red button.", True)
    assert bus.current.version == v + 1 and bus.current.final  # same words: same version
    goal = bus.current.goal
    bus.update("no, the blue one", True)
    assert bus.current.goal == goal + 1
    assert "red" in bus.current.text and "blue" in bus.current.text


async def setup(reply, delay=0.05, speculative="pause"):
    loop = asyncio.get_running_loop()
    latest, intents, device = LatestFrame(loop), IntentBus(), FakeDevice()
    f = frame(1, 0)
    latest.publish(f)
    latest.checked_t = 1e18
    executor = Executor(latest, intents, device, max_age=1e18)
    model = ScriptedModel(reply, delay)
    agent = ConcurrentAgent(model, latest, intents, executor, settle=0, speculative=speculative)
    tasks = [asyncio.create_task(executor.run()), asyncio.create_task(agent.run())]
    await asyncio.sleep(0)
    return latest, intents, device, model, executor, tasks


def run(coro):
    return asyncio.run(coro)


def test_runs_each_command_and_finishes():
    async def go():
        latest, intents, device, model, ex, tasks = await setup("CLICK 100 100\nTYPE hi\nDONE\n")
        intents.update("type hi in the box", True)
        await asyncio.sleep(0.3)
        assert device.ran == ["CLICK 100 100", "TYPE hi"]
        assert intents.goal_done and len(model.calls) == 1
        [t.cancel() for t in tasks]
    run(go())


def test_speculative_plan_waits_for_the_end_of_the_sentence():
    async def go():
        latest, intents, device, model, ex, tasks = await setup("CLICK 100 100\nDONE\n", delay=0.01)
        intents.update("click the button", False)
        await asyncio.sleep(0.05)
        assert model.calls == []  # still talking: no plan yet
        intents.update("click the button", False, paused=True)
        await asyncio.sleep(0.1)
        assert len(model.calls) == 1 and device.ran == []  # planned, not run
        intents.update("click the button", True)
        await asyncio.sleep(0.05)
        assert device.ran == ["CLICK 100 100"] and len(model.calls) == 1
        [t.cancel() for t in tasks]
    run(go())


def test_changed_sentence_drops_the_speculative_plan():
    async def go():
        latest, intents, device, model, ex, tasks = await setup(
            lambda instr, done: "CLICK 100 100\nDONE\n" if "red" in instr and "blue" not in instr else "CLICK 900 900\nDONE\n",
            delay=0.01, speculative="eager")
        intents.update("click red", False)
        await asyncio.sleep(0.05)
        intents.update("click red no blue", False)
        await asyncio.sleep(0.05)
        intents.update("click red no blue", True)
        await asyncio.sleep(0.1)
        assert device.ran == ["CLICK 900 900"]
        [t.cancel() for t in tasks]
    run(go())


def test_click_is_dropped_when_its_target_changed():
    async def go():
        # The model sees a button at the centre; by execution time it is gone.
        replies = iter(["CLICK 500 500\nDONE\n"])
        latest, intents, device, model, ex, tasks = await setup(lambda i, d: next(replies, "WAIT\n"), delay=0.05)
        latest.publish(frame(2, 0, bright_box=(900, 480, 1020, 600)))
        await asyncio.sleep(0)
        intents.update("click the button", True)
        await asyncio.sleep(0.01)
        latest.publish(frame(3, 0))  # button vanished while the model was answering
        await asyncio.sleep(0.2)
        assert device.ran == []
        assert len(model.calls) >= 2  # it looked again instead of clicking blind
        [t.cancel() for t in tasks]
    run(go())


def test_stop_cancels_without_asking_the_model():
    async def go():
        latest, intents, device, model, ex, tasks = await setup("CLICK 100 100\nDONE\n", delay=0.3)
        intents.update("click it", True)
        await asyncio.sleep(0.05)
        intents.update("stop", True)
        await asyncio.sleep(0.4)
        assert device.ran == [] and len(model.calls) == 1
        [t.cancel() for t in tasks]
    run(go())


def test_idle_screen_changes_cost_nothing():
    async def go():
        latest, intents, device, model, ex, tasks = await setup("DONE\n")
        for i in range(10):
            latest.publish(frame(10 + i, 0, bright_box=(i * 10, 0, i * 10 + 50, 50)))
            await asyncio.sleep(0.01)
        assert model.calls == []
        [t.cancel() for t in tasks]
    run(go())


def test_still_screen_is_not_too_old():
    """A frame published long ago is still exact if the observer keeps confirming it."""
    from skydive.clock import now
    from skydive.commands import parse as parse_cmd

    async def go():
        loop = asyncio.get_running_loop()
        latest, intents = LatestFrame(loop), IntentBus()
        old = frame(1, now() - 10)
        latest.publish(old)
        await asyncio.sleep(0)
        intents.update("click k", True)
        ex = Executor(latest, intents, FakeDevice(), max_age=4.0)
        cmd = parse_cmd("CLICK K | 500 500")
        cmd.frame, cmd.goal, cmd.intent_version, cmd.intent_key = old, intents.current.goal, intents.current.version, intents.current.key
        latest.checked_t = now() - 10
        assert ex.stale_reason(cmd) == "too old"  # observer silent: cannot vouch for it
        latest.checked_t = now()
        assert ex.stale_reason(cmd) is None  # observer just confirmed nothing changed
    run(go())
