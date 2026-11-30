"""Long recordings: parts, speakers across parts, what is paid for, and resuming."""

from __future__ import annotations

import logging
import shutil
import subprocess
import wave
from pathlib import Path

import pytest

SECRET = "Tēnā koutou"


@pytest.fixture
def lj(plugin, tmp_path, monkeypatch):
    monkeypatch.setenv(plugin.longjob.HOME_ENV, str(tmp_path / "jobs"))
    return plugin.longjob


cuts = []
RATE = 16  # samples a second, so a whole fake recording is small


def write_wav(path, seconds):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(b"\0\0" * int(seconds * RATE))


def fake_ffmpeg(cmd, **kw):
    if "null" in cmd:
        return subprocess.CompletedProcess(cmd, 0, b"", b"silence_end: 1810 | silence_duration: 2\n")
    cuts.append(cmd)
    if cmd[-1].endswith(".wav"):
        write_wav(cmd[-1], 4000)
    else:
        shutil.copyfile(cmd[cmd.index("-i") + 1], cmd[-1])
    return subprocess.CompletedProcess(cmd, 0, b"", b"")


class FakeClient:
    def __init__(self, plugin, fail=None):
        self.plugin = plugin
        self.started = []
        self.finished = []
        self.fail = fail or {}

    def start_task(self, path):
        self.started.append(path)
        return f"task-{len(self.started) - 1}"

    def finish_task(self, task):
        self.finished.append(task)
        error = self.fail.pop(task, None)
        if error:
            raise error
        from papareo_transcribe.papareo import Timed
        from papareo_transcribe.speakers import Cue

        if task == "task-silent":
            return Timed("")
        word = f"{SECRET} {task}."
        return Timed(word, (Cue(1, 5, word),))


def world(plugin, lj, tmp_path, duration=4000.0, speakers=True, count=2, diarize=None, papareo=None, samples=None):
    sent, said, used = [], [], []
    (tmp_path / "r.m4a").write_bytes(b"audio")
    job = lj.reserve(str(tmp_path / "r.m4a"), duration, "signal", "chat", "t.txt", speakers, count,
                     lambda a, b: Path(b).write_bytes(Path(a).read_bytes()))
    lj.prepare(job, fake_ffmpeg)
    env = lj.Env(
        papareo=papareo or FakeClient(plugin), diarize=diarize,
        attach=lambda name, text, caption: sent.append(text), say=said.append,
        samples=samples or {}, samples_used=lambda: used.append(1), run=fake_ffmpeg,
    )
    return job, env, sent, said, used


def run(plugin, lj, job, env):
    lj.run_job(job, env, plugin.transcribe.lay_out, "Transcript")


def two_voices(plugin):
    """Local numbering swaps between parts, as it does on real audio."""
    sp = plugin.speakers
    calls = []

    def diarize(path, count, samples, seconds, want_voices):
        assert want_voices is True
        flipped = len(calls) % 2 == 1
        calls.append(path)
        a, b = (1, 0) if flipped else (0, 1)
        return sp.Diarized(
            (sp.Turn(0, 3, a), sp.Turn(3, 6, b)), voices={a: (1.0, 0.0), b: (0.0, 1.0)}
        )

    return diarize


def alike_voices(plugin):
    """Two people in one room whose voices sound alike to the embedding model."""
    sp = plugin.speakers

    def diarize(path, count, samples, seconds, want_voices):
        return sp.Diarized(
            (sp.Turn(0, 3, 0), sp.Turn(3, 6, 1)), voices={0: (1.0, 0.0), 1: (0.95, 0.3)}
        )

    return diarize


def test_alike_voices_still_get_their_own_labels_when_the_count_is_known(plugin, lj, tmp_path):
    job, env, *_ = world(plugin, lj, tmp_path, diarize=alike_voices(plugin))
    run(plugin, lj, job, env)
    assert {person for _, _, person in job.turns} == {0, 1}


def test_parts_cover_everything_with_no_gaps(lj):
    parts = lj.plan_parts(15 * 3600.0, ())
    assert parts[0][0] == 0 and parts[-1][1] == 15 * 3600.0
    assert all(a[1] == b[0] for a, b in zip(parts, parts[1:]))
    assert len(parts) == 30


def test_parts_cut_at_the_nearest_quiet_moment(lj):
    parts = lj.plan_parts(4000.0, (1000.0, 1750.0, 1810.0))
    assert parts[0] == (0.0, 1810.0)


def test_a_quiet_moment_too_far_away_is_not_used(lj):
    assert lj.plan_parts(4000.0, (100.0,))[0] == (0.0, lj.CHUNK_S)


def test_no_tiny_part_at_the_end(lj):
    assert len(lj.plan_parts(lj.CHUNK_S + 60, ())) == 1


def test_silences_read_from_ffmpeg(lj):
    assert lj.silences("x", fake_ffmpeg) == [1809.0]


def test_silences_failing_means_fixed_cuts(lj):
    def broken(*a, **k):
        raise OSError

    assert lj.silences("x", broken) == []


def test_voices_are_linked_across_parts(lj):
    linker = lj.VoiceLinker(None)
    assert linker.person((1.0, 0.0)) == 0
    assert linker.person((0.0, 1.0)) == 1
    assert linker.person((0.99, 0.05)) == 0


def test_the_same_person_split_in_a_part_stays_one_person(lj):
    linker = lj.VoiceLinker(2)
    assert {linker.person((1.0, 0.0)), linker.person((0.9, 0.1))} == {0}


def test_never_more_people_than_they_said(lj):
    linker = lj.VoiceLinker(2)
    linker.person((1.0, 0.0))
    linker.person((0.0, 1.0))
    assert linker.person((0.7, -0.7)) in (0, 1)


def test_parts_are_sent_to_papa_reo_as_wav(plugin, lj, tmp_path):
    # Papa Reo's large endpoint fails every FLAC task (2026-11-12); WAV works.
    job, env, sent, said, _ = world(plugin, lj, tmp_path, speakers=False)
    run(plugin, lj, job, env)
    assert env.papareo.started and all(p.endswith(".wav") for p in env.papareo.started)
    assert len(sent) == 1


def test_cut_parts_are_real_wavs_that_add_up_exactly(lj, plugin, tmp_path):
    import wave
    job, env, *_ = world(plugin, lj, tmp_path, speakers=False)
    source = lj._folder(job) / job.source
    with wave.open(str(source), "rb") as w:
        whole = w.getnframes()
    total = 0
    for i in range(len(job.parts)):
        with wave.open(str(lj._cut(job, i, env.run)), "rb") as w:
            total += w.getnframes()
    assert total == whole


def test_parts_are_not_left_on_disk_after_separation(plugin, lj, tmp_path):
    job, env, *_ = world(plugin, lj, tmp_path, diarize=two_voices(plugin))
    lj._separate(job, env)
    assert not list(lj._folder(job).glob("part-*.wav"))


def test_more_voices_than_people_never_makes_extra_people(lj):
    linker = lj.VoiceLinker(2)
    out = linker.assign({0: (1.0, 0.0, 0.0), 1: (0.0, 1.0, 0.0), 2: (0.0, 0.0, 1.0)})
    assert set(out.values()) <= {0, 1}


def test_a_forced_match_does_not_change_that_persons_voice(lj):
    linker = lj.VoiceLinker(3)
    linker.assign({0: (1.0, 0.0, 0.0), 1: (0.0, 1.0, 0.0), 2: (0.0, 0.0, 1.0)})
    before = list(linker._people[2][0])
    # Person 2 is silent in this part; person 0's voice is split in two.
    linker.assign({0: (1.0, 0.02, 0.0), 1: (0.0, 1.0, 0.0), 5: (0.97, 0.0, 0.1)})
    assert linker._people[2][0] == before


def test_leftover_voices_go_to_the_closest_free_person_first(lj):
    linker = lj.VoiceLinker(3)
    linker.assign({0: (1.0, 0.0, 0.0), 1: (0.0, 1.0, 0.0)})
    # The least alike voice comes first, so arrival order alone would get it wrong.
    out = linker.assign({2: (0.0, 0.0, 1.0), 0: (1.0, 0.0, 0.0), 1: (0.0, 0.3, 0.95)})
    # One place left. Voice 1 is closer to the free person 1, so it takes that
    # place; voice 2, the least alike, becomes the new person.
    assert out[1] == 1 and out[2] == 2


def test_known_count_keeps_every_voice_in_a_part_apart(lj):
    # Six people in one room: their voices are alike enough to pass the link
    # threshold, but the separation was told six, so six labels come out.
    linker = lj.VoiceLinker(6)
    alike = {i: (1.0, 0.1 * i, 0.05 * i) for i in range(6)}
    people = linker.assign(alike)
    assert sorted(people.values()) == [0, 1, 2, 3, 4, 5]


def test_known_count_matches_parts_one_to_one(lj):
    linker = lj.VoiceLinker(2)
    first = linker.assign({0: (1.0, 0.0), 1: (0.0, 1.0)})
    second = linker.assign({7: (0.05, 1.0), 8: (1.0, 0.1)})
    assert second[7] == first[1] and second[8] == first[0]


def test_known_count_never_puts_two_voices_of_a_part_on_one_person(lj):
    linker = lj.VoiceLinker(2)
    linker.assign({0: (1.0, 0.0), 1: (0.0, 1.0)})
    both_like_zero = linker.assign({0: (1.0, 0.0), 1: (0.98, 0.2)})
    assert len(set(both_like_zero.values())) == 2


def test_unknown_count_may_still_merge_a_split_person(lj):
    linker = lj.VoiceLinker(None)
    assert set(linker.assign({0: (1.0, 0.0), 1: (0.9, 0.1)}).values()) == {0}


def test_a_new_person_is_kept_when_no_limit(lj):
    linker = lj.VoiceLinker(None)
    linker.person((1.0, 0.0))
    assert linker.person((0.0, 1.0)) == 1


def test_a_named_voice_is_that_person_whatever_it_sounds_like(lj):
    # People in one room sound alike, so by sound alone part two's voices link
    # the wrong way round. The person said who is who, and that wins.
    linker = lj.VoiceLinker(2)
    first = linker.assign({0: (1.0, 0.0), 1: (0.0, 1.0)}, {0: "Moana", 1: "Aroha"})
    second = linker.assign({0: (0.9, 0.3), 1: (0.3, 0.9)}, {0: "Aroha", 1: "Moana"})
    assert second[0] == first[1] and second[1] == first[0]
    assert linker.names() == {first[0]: "Moana", first[1]: "Aroha"}


def test_a_named_voice_frees_the_others_to_be_matched_by_sound(lj):
    linker = lj.VoiceLinker(3)
    first = linker.assign({0: (1.0, 0.0, 0.0), 1: (0.0, 1.0, 0.0), 2: (0.0, 0.0, 1.0)}, {0: "Moana"})
    # Voice 5 sounds most like Moana, but Moana is pointed to elsewhere in this part.
    second = linker.assign({5: (0.9, 0.4, 0.0), 6: (0.8, 0.0, 0.1), 7: (0.0, 0.1, 1.0)}, {6: "Moana"})
    assert second[6] == first[0] and second[5] == first[1] and second[7] == first[2]


def test_a_name_first_given_late_goes_to_a_person_without_one(lj):
    linker = lj.VoiceLinker(2)
    first = linker.assign({0: (1.0, 0.0), 1: (0.0, 1.0)}, {0: "Moana"})
    # Sounds a little more like Moana, but Moana already has a name.
    second = linker.assign({0: (0.75, 0.66)}, {0: "Aroha"})
    assert second[0] == first[1]
    assert linker.names() == {first[0]: "Moana", first[1]: "Aroha"}


def test_a_new_name_with_everyone_named_takes_the_free_place(lj):
    linker = lj.VoiceLinker(2)
    linker.assign({0: (1.0, 0.0), 1: (0.0, 1.0)}, {0: "Moana", 1: "Aroha"})
    out = linker.assign({0: (1.0, 0.0), 1: (0.9, 0.44)}, {0: "Moana", 1: "Kiri"})
    assert out == {0: 0, 1: 1}
    assert linker.names() == {0: "Moana", 1: "Aroha"}


def test_a_voice_with_no_name_cannot_take_a_new_names_only_place(lj):
    linker = lj.VoiceLinker(2)
    linker.assign({0: (1.0, 0.0), 1: (0.0, 1.0)}, {0: "Moana"})
    out = linker.assign({0: (0.1, 1.0), 1: (0.6, 0.8)}, {1: "Aroha"})
    assert out == {0: 0, 1: 1}
    assert linker.names() == {0: "Moana", 1: "Aroha"}


def test_more_names_than_people_names_each_person_by_their_own_voice(lj):
    linker = lj.VoiceLinker(2)
    out = linker.assign({0: (1.0, 0.1), 1: (1.0, 0.0), 2: (0.0, 1.0)}, {0: "A", 1: "B", 2: "C"})
    names = linker.names()
    assert len(names) == 2
    for local, name in {0: "A", 1: "B", 2: "C"}.items():
        if name in names.values():
            assert names[out[local]] == name
    sure = [local for local in out if list(out.values()).count(out[local]) == 1]
    assert all(out[local] in names for local in sure)


def test_a_pinned_voice_that_sounds_wrong_does_not_change_the_stored_voice(lj):
    linker = lj.VoiceLinker(2)
    linker.assign({0: (1.0, 0.0), 1: (0.0, 1.0)}, {0: "Moana", 1: "Aroha"})
    before = list(linker._people[0][0])
    assert linker.assign({0: (0.0, 1.0)}, {0: "Moana"}) == {0: 0}
    assert linker._people[0][0] == before


def test_names_steer_linking_without_a_known_count(lj):
    linker = lj.VoiceLinker(None)
    first = linker.assign({0: (1.0, 0.0), 1: (0.0, 1.0)}, {0: "Moana", 1: "Aroha"})
    second = linker.assign({0: (0.9, 0.3), 1: (0.3, 0.9)}, {0: "Aroha", 1: "Moana"})
    assert second[0] == first[1] and second[1] == first[0]


def test_a_name_for_a_voice_too_short_to_compare_is_ignored(lj):
    linker = lj.VoiceLinker(2)
    assert linker.assign({0: (1.0, 0.0)}, {3: "Moana"}) == {0: 0}
    assert linker.names() == {}


def test_names_keep_people_the_same_across_parts_of_a_job(plugin, lj, tmp_path):
    sp = plugin.speakers
    calls = []

    def diarize(path, count, samples, seconds, want_voices, times=None):
        calls.append(path)
        if len(calls) == 1:
            return sp.Diarized((sp.Turn(0, 3, 0), sp.Turn(3, 6, 1)), {0: "Moana", 1: "Aroha"},
                               voices={0: (1.0, 0.0), 1: (0.0, 1.0)})
        # Same order of speaking, but each now sounds more like the other.
        return sp.Diarized((sp.Turn(0, 3, 0), sp.Turn(3, 6, 1)), {0: "Moana", 1: "Aroha"},
                           voices={0: (0.3, 0.9), 1: (0.9, 0.3)})

    job, env, *_ = world(plugin, lj, tmp_path, diarize=diarize)
    job.times = {"Moana": [[1.0, 2.0], [1801.0, 1802.0]], "Aroha": [[4.0, 5.0], [1804.0, 1805.0]]}
    lj._separate(job, env)
    assert len(calls) >= 2
    moana = next(p for p, n in job.names.items() if n == "Moana")
    assert [t[2] for t in job.turns[:4]] == [int(moana), 1 - int(moana)] * 2
    assert sorted(job.names.values()) == ["Aroha", "Moana"]


def test_one_file_with_steady_labels_and_real_times(plugin, lj, tmp_path, caplog):
    job, env, sent, said, _ = world(plugin, lj, tmp_path, diarize=two_voices(plugin))
    with caplog.at_level(logging.DEBUG):
        run(plugin, lj, job, env)
    assert len(sent) == 1 and not said
    text = sent[0]
    assert "[00:01] Speaker 1" in text and "Speaker 3" not in text
    assert SECRET not in caplog.text and text.rstrip().endswith(plugin.papareo.NOTICE)


def test_times_move_along_and_people_stay_the_same_across_parts(plugin, lj, tmp_path):
    job, env, *_ = world(plugin, lj, tmp_path, diarize=two_voices(plugin))
    seen = {}

    def spy(cues, text, diarized, hints):
        seen.update(cues=cues, turns=diarized.turns)
        return text, cues, False

    lj.run_job(job, env, spy, "Transcript")
    starts = [c.start for c in seen["cues"]]
    assert starts == [job_start + 1 for job_start, _ in job.parts]
    turns = seen["turns"]
    assert turns[2].start == job.parts[1][0]
    # The fake swaps its local numbers in every second part: the people must not swap.
    assert [t.speaker for t in turns[:4]] == [0, 1, 0, 1]


def test_the_job_folder_is_gone_when_done(plugin, lj, tmp_path):
    job, env, *_ = world(plugin, lj, tmp_path, diarize=two_voices(plugin))
    run(plugin, lj, job, env)
    assert not (lj.jobs_home() / job.id).exists()


def test_nothing_is_paid_for_if_separation_fails(plugin, lj, tmp_path):
    def broken(*a):
        raise plugin.speakers.DiarizeError("speaker separation failed", True)

    client = FakeClient(plugin)
    job, env, sent, said, used = world(plugin, lj, tmp_path, diarize=broken, papareo=client)
    run(plugin, lj, job, env)
    assert client.started == [] and not sent and "nothing was spent" in said[0] and used == [1]
    assert not (lj.jobs_home() / job.id).exists()


def test_a_silent_part_does_not_stop_the_job(plugin, lj, tmp_path):
    sp = plugin.speakers
    diarize = two_voices(plugin)
    seen = []

    def some_silent(path, count, samples, seconds, want):
        seen.append(path)
        if len(seen) == 1:
            raise sp.NoSpeech("no speech", True)
        return diarize(path, count, samples, seconds, want)

    job, env, sent, said, _ = world(plugin, lj, tmp_path, diarize=some_silent)
    run(plugin, lj, job, env)
    assert len(sent) == 1 and not said


def test_voice_clips_go_before_any_money_is_spent(plugin, lj, tmp_path):
    order = []
    client = FakeClient(plugin)
    original = client.start_task
    client.start_task = lambda p: (order.append("paid"), original(p))[1]
    job, env, *_ = world(plugin, lj, tmp_path, diarize=two_voices(plugin), papareo=client, samples={"Aroha": "x"})
    env.samples_used = lambda: order.append("clips gone")
    run(plugin, lj, job, env)
    assert order[0] == "clips gone" and order[1] == "paid"


def test_resuming_never_pays_twice(plugin, lj, tmp_path):
    lost = plugin.papareo.PaidButLost("lost")
    client = FakeClient(plugin, fail={"task-1": lost})
    job, env, sent, said, _ = world(plugin, lj, tmp_path, diarize=two_voices(plugin), papareo=client)
    run(plugin, lj, job, env)
    assert not sent and "resume" in said[0]
    assert len(client.started) == 2

    again = lj.latest_for("signal", "chat")
    assert again.tasks == ["task-0", "task-1", None] or again.tasks == ["task-0", "task-1"]
    env.say = said.append
    diarize_must_not_run = lj.Env(**{**env.__dict__, "diarize": None})
    run(plugin, lj, again, diarize_must_not_run)
    assert len(client.started) == len(again.parts) and len(sent) == 1


def test_a_task_papa_reo_failed_is_uploaded_again(plugin, lj, tmp_path):
    client = FakeClient(plugin, fail={"task-0": plugin.papareo.TaskFailed("failed")})
    job, env, sent, said, _ = world(plugin, lj, tmp_path, speakers=False, count=None, papareo=client)
    run(plugin, lj, job, env)
    assert lj.latest_for("signal", "chat").tasks[0] is None


def test_a_failed_send_keeps_the_job_and_resending_is_free(plugin, lj, tmp_path):
    client = FakeClient(plugin)
    job, env, sent, said, _ = world(plugin, lj, tmp_path, diarize=two_voices(plugin), papareo=client)

    def broken(*a):
        raise RuntimeError(SECRET)

    good = env.attach
    env.attach = broken
    run(plugin, lj, job, env)
    assert "check if it arrived" in said[0] and SECRET not in said[0]
    uploads = len(client.started)
    env.attach = good
    run(plugin, lj, lj.latest_for("signal", "chat"), env)
    assert len(sent) == 1 and len(client.started) == uploads


def test_no_text_or_voice_is_ever_on_disk(plugin, lj, tmp_path):
    client = FakeClient(plugin, fail={"task-1": plugin.papareo.PaidButLost("x")})
    job, env, *_ = world(plugin, lj, tmp_path, diarize=two_voices(plugin), papareo=client)
    run(plugin, lj, job, env)
    saved = (lj.jobs_home() / job.id / lj.JOB_FILE).read_text()
    assert SECRET not in saved and "voices" not in saved


def test_the_folder_is_private(plugin, lj, tmp_path):
    job, *_ = world(plugin, lj, tmp_path)
    assert (lj.jobs_home() / job.id).stat().st_mode & 0o077 == 0


def test_old_jobs_are_swept(plugin, lj, tmp_path):
    job, *_ = world(plugin, lj, tmp_path)
    lj.sweep(now=lambda: 10**12)
    assert not (lj.jobs_home() / job.id).exists()


def test_another_chats_job_is_not_resumed(plugin, lj, tmp_path):
    world(plugin, lj, tmp_path)
    assert lj.latest_for("signal", "someone-else") is None


def test_only_one_job_at_a_time(lj):
    held = []
    assert lj.start(lambda: None, spawn=held.append)
    assert lj.is_busy() and not lj.start(lambda: None, spawn=held.append)
    held[0]()
    assert not lj.is_busy()


def test_refusals_come_before_any_spend(lj, tmp_path):
    f = tmp_path / "a.m4a"
    f.write_bytes(b"x")
    ask = lj.refusal(str(f), 54000.0, True, None, object(), True)
    assert "how many people" in ask
    assert "attached directly" in lj.refusal(str(f), 54000.0, False, None, None, False)
    assert "hours" in lj.refusal(str(f), lj.MAX_JOB_S + 1, False, None, None, True)
    assert "not installed" in lj.refusal(str(f), 54000.0, True, 4, None, True)
    assert lj.refusal(str(f), 54000.0, True, 4, object(), True) is None


def test_it_asks_before_spending(lj):
    answer = lj.confirmation(15 * 3600.0)
    assert answer["needs_agreement"] and answer["hours"] == 15.0 and answer["parts"] == 30
    assert "long_job_ok" in answer["note"] and answer["sent"] is False


@pytest.fixture
def tool(plugin, lj, monkeypatch):
    registered = []

    class Ctx:
        def register_tool(self, **kw):
            registered.append(kw)

    monkeypatch.setenv("PAPAREO_API_KEY", "k")
    monkeypatch.setenv("PAPAREO_DIRECT_PLATFORMS", "signal")
    monkeypatch.setattr(plugin, "_bridge_problem", lambda: "no bridge")
    monkeypatch.setattr(plugin.deliver, "session_platform", lambda: "signal")
    monkeypatch.setattr(plugin, "probe_duration", lambda path: 15 * 3600.0)
    monkeypatch.setattr(plugin.Diarizer, "why_not", lambda self: None)
    plugin.register(Ctx())
    return registered[0]["handler"]


def call(tool, path, **kw):
    import json

    return json.loads(tool({"path": str(path), "engine": "papareo", "chosen_by_person": True, **kw}))


def test_tool_asks_before_starting_and_starts_nothing(tool, lj, tmp_path):
    f = tmp_path / "r.m4a"
    f.write_bytes(b"x")
    answer = call(tool, f)
    assert answer["needs_agreement"] and answer["sent"] is False and lj.latest_for("signal", "chat") is None


def test_tool_asks_how_many_people_first(tool, tmp_path):
    f = tmp_path / "r.m4a"
    f.write_bytes(b"x")
    assert "how many people" in call(tool, f, speakers=True, long_job_ok=True)["error"]


def test_tool_starts_once_agreed_and_keeps_the_original(plugin, tool, lj, tmp_path, monkeypatch):
    f = tmp_path / "r.m4a"
    f.write_bytes(b"x")
    monkeypatch.setattr(plugin.deliver, "bind", lambda: plugin.deliver.Bound("signal", "chat", "", "", lambda *a: None, lambda m: None))
    monkeypatch.setattr(lj, "silences", lambda *a: [])
    monkeypatch.setattr(lj, "start", lambda work, spawn=None: True)
    answer = call(tool, f, long_job_ok=True)
    assert answer["started"] is True and f.exists()


def test_tool_has_nothing_to_resume(plugin, tool, monkeypatch):
    monkeypatch.setattr(plugin.deliver, "bind", lambda: plugin.deliver.Bound("signal", "chat", "", "", lambda *a: None, lambda m: None))
    assert "no stopped long job" in call(tool, "", resume_job=True)["error"]


def test_a_short_recording_is_not_a_job(plugin, tool, lj, tmp_path, monkeypatch):
    f = tmp_path / "r.m4a"
    f.write_bytes(b"x")
    monkeypatch.setattr(plugin, "probe_duration", lambda path: 60.0)
    assert "needs_agreement" not in call(tool, f)


def test_a_long_file_whose_header_is_silent_still_asks_first(plugin, tool, tmp_path, monkeypatch):
    f = tmp_path / "r.webm"
    f.write_bytes(b"x")
    monkeypatch.setattr(plugin, "probe_duration", lambda path: None)
    monkeypatch.setattr(plugin.longjob, "measure", lambda path: 7200.0)
    assert call(tool, f)["needs_agreement"] is True


def test_a_length_that_cannot_be_told_is_not_paid_for(plugin, tool, tmp_path, monkeypatch):
    f = tmp_path / "r.m4a"
    f.write_bytes(b"x")

    def broken(path):
        raise OSError("no ffprobe")

    monkeypatch.setattr(plugin, "probe_duration", broken)
    assert "nothing was spent" in call(tool, f)["error"]


def test_measure_reads_the_decoded_length(lj):
    def run(cmd, **kw):
        return subprocess.CompletedProcess(cmd, 0, b"", b"size=N/A time=00:01:00.00\rsize=N/A time=15:00:01.50 bitrate=N/A\n")

    assert lj.measure("x", run) == 54001.5


def test_measure_gives_up_cleanly(lj):
    assert lj.measure("x", lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, b"", b"")) is None


def test_busy_leaves_nothing_that_could_be_paid_for_later(plugin, tool, lj, tmp_path, monkeypatch):
    f = tmp_path / "r.m4a"
    f.write_bytes(b"x")
    monkeypatch.setattr(plugin.deliver, "bind", lambda: plugin.deliver.Bound("signal", "chat", "", "", lambda *a: None, lambda m: None))
    monkeypatch.setattr(lj, "start", lambda work, spawn=None: False)
    assert "another long" in call(tool, f, long_job_ok=True)["error"]
    assert lj.latest_for("signal", "chat") is None


def test_a_restart_before_preparing_still_carries_on(plugin, lj, tmp_path):
    f = tmp_path / "r.m4a"
    f.write_bytes(b"x")
    job = lj.reserve(str(f), 4000.0, "signal", "chat", "t.txt", False, None, lambda a, b: Path(b).write_bytes(b"x"))
    client = FakeClient(plugin)
    sent = []
    env = lj.Env(papareo=client, diarize=None, attach=lambda n, t, c: sent.append(t), say=lambda m: None, run=fake_ffmpeg)
    run(plugin, lj, lj.latest_for("signal", "chat"), env)
    assert len(sent) == 1 and client.started and not (lj.jobs_home() / job.id).exists()


def test_resume_refuses_where_direct_delivery_was_removed(plugin, tool, monkeypatch):
    registered = []

    class Ctx:
        def register_tool(self, **kw):
            registered.append(kw)

    monkeypatch.setenv("PAPAREO_DIRECT_PLATFORMS", "matrix")
    plugin.register(Ctx())
    assert "attached directly" in call(registered[0]["handler"], "", resume_job=True)["error"]


def test_parts_hold_every_sample_exactly_once(plugin, lj, tmp_path):
    job, env, *_ = world(plugin, lj, tmp_path, speakers=False, count=None)
    source = lj.jobs_home() / job.id / job.source
    with wave.open(str(source), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(b"".join(i.to_bytes(2, "little") for i in range(4000 * RATE % 60000)) * (4000 * RATE // 60000 + 1))
    with wave.open(str(source)) as w:
        everything = w.readframes(w.getnframes())

    def keep_wav(cmd, **kw):
        shutil.copyfile(cmd[cmd.index("-i") + 1], cmd[-1])
        return subprocess.CompletedProcess(cmd, 0, b"", b"")

    joined = b""
    for index in range(len(job.parts)):
        with wave.open(str(lj._cut(job, index, keep_wav))) as w:
            joined += w.readframes(w.getnframes())
    assert joined == everything and len(job.parts) > 1


def test_the_true_length_decides_the_parts(plugin, lj, tmp_path):
    job, *_ = world(plugin, lj, tmp_path, duration=99999.0)
    assert job.parts[-1][1] == 4000.0 and job.source == lj.SOURCE


def test_an_unreadable_recording_stops_with_nothing_left(plugin, lj, tmp_path):
    f = tmp_path / "r.m4a"
    f.write_bytes(b"x")
    job = lj.reserve(str(f), 4000.0, "signal", "chat", "t.txt", False, None, lambda a, b: Path(b).write_bytes(b"x"))
    client = FakeClient(plugin)
    said = []
    env = lj.Env(papareo=client, diarize=None, attach=lambda *a: None, say=said.append,
                 run=lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, b"", b""))
    run(plugin, lj, job, env)
    assert "nothing was spent" in said[0] and not client.started and not (lj.jobs_home() / job.id).exists()


def test_a_recording_with_no_audio_is_not_paid_for(plugin, lj, tmp_path):
    f = tmp_path / "r.m4a"
    f.write_bytes(b"x")
    job = lj.reserve(str(f), 4000.0, "signal", "chat", "t.txt", False, None, lambda a, b: Path(b).write_bytes(b"x"))

    def empty(cmd, **kw):
        write_wav(cmd[-1], 0)
        return subprocess.CompletedProcess(cmd, 0, b"", b"")

    client = FakeClient(plugin)
    said = []
    run(plugin, lj, job, lj.Env(papareo=client, diarize=None, attach=lambda *a: None, say=said.append, run=empty))
    assert "no audio" in said[0] and not client.started


def test_a_recording_with_no_speech_is_not_paid_for(plugin, lj, tmp_path):
    def nobody(*a):
        raise plugin.speakers.NoSpeech("no speech", True)

    client = FakeClient(plugin)
    job, env, sent, said, _ = world(plugin, lj, tmp_path, diarize=nobody, papareo=client)
    run(plugin, lj, job, env)
    assert client.started == [] and not sent and "nothing was spent" in said[0]


def test_a_failed_upload_admits_it_could_charge_again(plugin, lj, tmp_path):
    client = FakeClient(plugin)

    def broken(path):
        raise plugin.papareo.PapareoError("Papa Reo timed out")

    client.start_task = broken
    job, env, sent, said, _ = world(plugin, lj, tmp_path, speakers=False, count=None, papareo=client)
    run(plugin, lj, job, env)
    assert "charged twice" in said[0] and lj.latest_for("signal", "chat").state == "stopped"


def test_unmatched_clips_are_reported_with_the_file(plugin, lj, tmp_path):
    captions = []
    job, env, *_ = world(plugin, lj, tmp_path, diarize=two_voices(plugin), samples={"Aroha": "x"})
    env.attach = lambda name, text, caption: captions.append(caption)
    run(plugin, lj, job, env)
    assert "Aroha" in captions[0]


def test_a_part_without_timings_is_reported(plugin, lj, tmp_path):
    from papareo_transcribe.papareo import Timed

    captions = []
    client = FakeClient(plugin)
    client.finish_task = lambda task: Timed("kupu.")
    job, env, *_ = world(plugin, lj, tmp_path, diarize=two_voices(plugin), papareo=client)
    env.attach = lambda name, text, caption: captions.append(caption)
    run(plugin, lj, job, env)
    assert "no timings" in captions[0] and SECRET not in captions[0]


def recover(lj, bind, work, allowed=lambda job: True):
    lj.recover(bind, work, allowed, spawn=lambda go: go(), wait=lambda s: None)


def test_a_restart_carries_on_and_says_so(plugin, lj, tmp_path):
    job, *_ = world(plugin, lj, tmp_path, speakers=False, count=None)
    ran, said = [], []

    def work(j, attach, say):
        ran.append(j.id)
        lj.forget(j)

    recover(lj, lambda j: (lambda *a: None, said.append), work)
    assert ran == [job.id] and "restarted" in said[0] and not lj.is_busy()


def test_a_reload_during_a_running_job_does_nothing(plugin, lj, tmp_path):
    world(plugin, lj, tmp_path, speakers=False, count=None)
    lock = lj._take_lock()
    ran = []
    try:
        recover(lj, lambda j: (lambda *a: None, lambda m: None), lambda *a: ran.append(1))
    finally:
        lock.close()
    assert ran == []


def test_a_job_that_finished_while_waiting_is_not_run_again(plugin, lj, tmp_path):
    job, *_ = world(plugin, lj, tmp_path, speakers=False, count=None)
    ran = []

    def bind(j):
        lj.forget(job)  # it finished between the first look and taking the lock
        return (lambda *a: None, lambda m: None)

    recover(lj, bind, lambda *a: ran.append(1))
    assert ran == []


def test_recovery_refuses_where_direct_delivery_was_removed(plugin, lj, tmp_path):
    job, *_ = world(plugin, lj, tmp_path, speakers=False, count=None)
    ran, said = [], []
    recover(lj, lambda j: (lambda *a: None, said.append), lambda *a: ran.append(1), allowed=lambda j: False)
    assert ran == [] and "stopped" in said[0] and lj.latest_for("signal", "chat").state == "stopped"


def test_a_job_keeps_its_thread_and_profile(lj, tmp_path):
    f = tmp_path / "r.m4a"
    f.write_bytes(b"x")
    job = lj.reserve(str(f), 4000.0, "signal", "chat", "t.txt", False, None, lambda a, b: Path(b).write_bytes(b"x"), "th", "pr")
    again = lj.latest_for("signal", "chat")
    assert (again.thread_id, again.profile) == ("th", "pr") and again.id == job.id


def test_a_stopped_job_waits_to_be_asked(plugin, lj, tmp_path):
    client = FakeClient(plugin, fail={"task-0": plugin.papareo.PaidButLost("x")})
    job, env, *_ = world(plugin, lj, tmp_path, speakers=False, count=None, papareo=client)
    run(plugin, lj, job, env)
    assert lj.running_jobs() == []


def test_a_process_with_no_gateway_never_runs_a_job(plugin, lj, tmp_path, monkeypatch):
    world(plugin, lj, tmp_path, speakers=False, count=None)
    monkeypatch.setattr(lj, "RECOVER_TRIES", 3)
    ran = []

    def no_gateway(job):
        raise plugin.deliver.NoChat("no running gateway")

    recover(lj, no_gateway, lambda *a: ran.append(1))
    assert ran == []


def test_registering_sweeps_old_recordings(plugin, lj, tmp_path):
    import os

    job, *_ = world(plugin, lj, tmp_path, speakers=False, count=None)
    os.utime(lj.jobs_home() / job.id, (1_000_000.0, 1_000_000.0))
    ran = []
    recover(lj, lambda j: (lambda *a: None, lambda m: None), lambda *a: ran.append(1))
    assert ran == [] and not (lj.jobs_home() / job.id).exists()


def test_a_vanishing_folder_does_not_crash_the_lookup(plugin, lj, tmp_path, monkeypatch):
    job, *_ = world(plugin, lj, tmp_path)
    (lj.jobs_home() / "ghost").mkdir()
    assert lj.latest_for("signal", "chat").id == job.id


def test_old_jobs_cannot_be_resumed(plugin, lj, tmp_path, monkeypatch):
    job, *_ = world(plugin, lj, tmp_path)
    import os

    old = 1_000_000.0
    os.utime(lj.jobs_home() / job.id, (old, old))
    assert lj.latest_for("signal", "chat") is None


def test_a_silent_part_is_mentioned(plugin, lj, tmp_path):
    from papareo_transcribe.papareo import Timed

    captions = []
    client = FakeClient(plugin)
    original = client.finish_task
    client.finish_task = lambda task: Timed("") if task == "task-1" else original(task)
    job, env, *_ = world(plugin, lj, tmp_path, speakers=False, count=None, papareo=client)
    env.attach = lambda n, t, c: captions.append(c)
    run(plugin, lj, job, env)
    assert "no words" in captions[0]


def test_a_cut_off_recording_is_mentioned(plugin, lj, tmp_path):
    captions = []
    job, env, *_ = world(plugin, lj, tmp_path, duration=8000.0, speakers=False, count=None)
    env.attach = lambda n, t, c: captions.append(c)
    run(plugin, lj, job, env)
    assert "cut off" in captions[0] and "2.2 hours" in captions[0]


def test_a_stopped_job_blocks_a_new_one_until_decided(plugin, tool, lj, tmp_path, monkeypatch):
    bound = lambda: plugin.deliver.Bound("signal", "chat", "", "", lambda *a: None, lambda m: None)  # noqa: E731
    monkeypatch.setattr(plugin.deliver, "bind", bound)
    client = FakeClient(plugin, fail={"task-0": plugin.papareo.PaidButLost("x")})
    job, env, *_ = world(plugin, lj, tmp_path, speakers=False, count=None, papareo=client)
    run(plugin, lj, job, env)
    f = tmp_path / "again.m4a"
    f.write_bytes(b"x")
    answer = call(tool, f)["error"]
    assert "already be paid" in answer and "t.txt" in answer
    assert call(tool, "", discard_job=True)["discarded"] is True
    assert call(tool, f)["needs_agreement"] is True


def test_recovery_never_spins_when_it_cannot_save(plugin, lj, tmp_path, monkeypatch):
    world(plugin, lj, tmp_path, speakers=False, count=None)
    said = []
    monkeypatch.setattr(lj, "_mark_stopped", lambda job: None)
    recover(lj, lambda j: (lambda *a: None, said.append), lambda *a: None, allowed=lambda j: False)
    assert len(said) == 1



def test_a_failed_upload_says_why(plugin, lj, tmp_path, caplog):
    client = FakeClient(plugin)

    def refused(path):
        raise plugin.papareo.PapareoError("Papa Reo upload failed with HTTP 413")

    client.start_task = refused
    job, env, sent, said, _ = world(plugin, lj, tmp_path, speakers=False, count=None, papareo=client)
    with caplog.at_level("WARNING"):
        run(plugin, lj, job, env)
    assert "HTTP 413" in said[0]
    assert "HTTP 413" in caplog.text


def test_losing_touch_says_why(plugin, lj, tmp_path, caplog):
    PaidButLost, PapareoError = plugin.papareo.PaidButLost, plugin.papareo.PapareoError
    lost = PaidButLost("Papa Reo may have charged for this")
    lost.__cause__ = PapareoError("Papa Reo status check failed with HTTP 502")
    client = FakeClient(plugin, fail={"task-0": lost})
    job, env, sent, said, _ = world(plugin, lj, tmp_path, speakers=False, count=None, papareo=client)
    with caplog.at_level("WARNING"):
        run(plugin, lj, job, env)
    assert "HTTP 502" in said[0]
    assert "HTTP 502" in caplog.text


def test_moments_go_to_the_part_they_fall_in(lj):
    here = lj._times_in({"Moana": [[100, 110], [1900, 1910]], "Aroha": [[1795, 1805]]}, 1800, 3600)
    assert here == {"Moana": [(100.0, 110.0)], "Aroha": [(0.0, 5.0)]}
    assert lj._times_in({"Moana": [[100, 110]]}, 1800, 3600) == {}


def test_a_long_job_passes_each_part_its_moments(plugin, lj, tmp_path):
    sp = plugin.speakers
    seen = []

    def diarize(path, count, samples, seconds, want_voices, times=None):
        seen.append(times)
        return sp.Diarized((sp.Turn(0, 3, 0),), {0: "Moana"} if times else {}, voices={0: (1.0, 0.0)})

    job, env, sent, said, _ = world(plugin, lj, tmp_path, diarize=diarize)
    job.times = {"Moana": [[10.0, 20.0]]}
    run(plugin, lj, job, env)
    assert seen[0] == {"Moana": [(10.0, 20.0)]} and all(t is None for t in seen[1:])
    assert "Moana" in sent[0]
