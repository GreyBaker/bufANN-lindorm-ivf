"""Tiny Python-only orchestration tests: no ANN build, GT job or cache eviction."""

import copy
import csv
import io
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmark/experiments"))
import spacev100m as driver


class OrchestrationTests(unittest.TestCase):
    def test_download_resumes_partial_and_reuses_final(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            partial = root / "base.1B.i8bin.partial"
            partial.write_bytes(b"prefix")
            def curl(command, check):
                self.assertTrue(check)
                self.assertEqual(command[command.index("--continue-at") + 1], "-")
                self.assertEqual(command[-1], driver.DATASET_URL + "/base.1B.i8bin")
                self.assertEqual(partial.read_bytes(), b"prefix")
                Path(command[command.index("--output") + 1]).write_bytes(b"prefix-rest")
            with mock.patch.object(driver.subprocess, "run", side_effect=curl) as process:
                path = driver.download_dataset(root, "base.1B.i8bin")
                self.assertEqual(path.read_bytes(), b"prefix-rest")
                self.assertFalse(partial.exists())
                self.assertEqual(driver.download_dataset(root, path.name), path)
            self.assertEqual(process.call_count, 1)

    def test_failed_download_retains_partial_without_promoting_it(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            partial = root / "base.1B.i8bin.partial"
            partial.write_bytes(b"prefix")
            with mock.patch.object(driver.subprocess, "run",
                                   side_effect=subprocess.CalledProcessError(18, "curl")):
                with self.assertRaises(subprocess.CalledProcessError):
                    driver.download_dataset(root, "base.1B.i8bin")
            self.assertEqual(partial.read_bytes(), b"prefix")
            self.assertFalse((root / "base.1B.i8bin").exists())

    def test_prepare_defaults_to_downloads_and_25_epochs_with_local_overrides(self):
        for local in (False, True):
            with self.subTest(local=local), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary) / "run"
                command = ["prepare", "--root", str(root),
                           "--ivf-build-dir", str(root / "ivf"),
                           "--spfresh-build-dir", str(root / "spfresh"),
                           "--pq-build-dir", str(root / "pq")]
                if local:
                    source, queries = Path(temporary) / "base", Path(temporary) / "queries"
                    source.touch()
                    queries.touch()
                    command.extend(("--source", str(source), "--queries", str(queries)))
                def download(directory, name):
                    path = directory / name
                    path.parent.mkdir(exist_ok=True)
                    path.touch()
                    return path
                with mock.patch.object(driver, "tool_paths", return_value={"gt": sys.executable}), \
                        mock.patch.object(driver, "download_dataset", side_effect=download) as downloads, \
                        mock.patch.object(driver, "header", side_effect=[(1402020720, 100), (29316, 100)]), \
                        mock.patch.object(driver, "prepare") as prepare, \
                        mock.patch.object(sys, "stdout", io.StringIO()):
                    self.assertEqual(driver.main(command), 0)
                    self.assertEqual(driver.main(command), 0)  # Frozen root: no redownload.
                config = prepare.call_args.args[1]
                workload = config["profile"]["workload"]
                self.assertEqual(workload["epochs"], 25)
                self.assertEqual(workload["barriers"], [0, 1, 5, 10, 15, 20, 25])
                self.assertEqual(driver.milestone_query_counts(workload),
                                 {epoch: 1800 for epoch in (5, 10, 15, 20)})
                self.assertEqual(config["label"], "spacev100m-25-epochs")
                if local:
                    downloads.assert_not_called()
                    self.assertEqual(config["source"], str(source.resolve()))
                else:
                    self.assertEqual(downloads.call_count, 2)
                    self.assertEqual(downloads.call_args_list[0].args,
                                     (Path(temporary).resolve() / "downloads", "base.1B.i8bin"))

    def test_done_tasks_reused_failed_attempts_preserved_and_retry_fresh(self):
        with tempfile.TemporaryDirectory() as temporary:
            root, attempts = Path(temporary), []
            def operation(attempt):
                attempts.append(attempt)
                (attempt / "evidence.txt").write_text("keep")
                if len(attempts) == 1:
                    raise ValueError("injected")
                return {"value": 1}
            with self.assertRaisesRegex(ValueError, "injected"):
                driver.task(root, "fixture", operation)
            self.assertEqual(driver.task(root, "fixture", operation), {"value": 1})
            self.assertEqual(driver.task(root, "fixture", operation), {"value": 1})
            self.assertEqual(len(attempts), 2)
            self.assertTrue((attempts[0] / "failure.json").exists())
            self.assertNotEqual(attempts[0], attempts[1])

    def test_completed_native_attempt_recovers_inactive_neighbors_without_replaying(self):
        for recover_command in (False, True):
            with self.subTest(recover_command=recover_command), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                profile = driver.read_json(driver.PRESET)
                profile["dataset"].update(base_count=10, query_counts={"replay": 1, "end": 1})
                profile["workload"].update(epochs=1, per_epoch=1, barriers=[0, 1])
                profile["workload"]["milestone_queries"] = {"1": 1} if recover_command else {}
                config = {"id": "test", "label": "spacev100m-1-epochs", "profile": profile,
                          "queries": str(root / "source-queries.bin"), "tools": {"spfresh_spacev": "unused"}}
                driver.write_json(root / "experiment.json", config)
                shared = {key: {"path": str(root / key)} for key in ("inputs", "queries", "trace")}
                (root / "inputs").mkdir()
                (root / "queries").mkdir()
                (root / "trace").mkdir()
                (root / "inputs/combined.bin").write_bytes(struct.pack("<II", 12, 1) + bytes(range(12)))
                thresholds = {}
                for cohort, epoch in (("replay", 0), ("replay", 1), ("end", 1)):
                    (root / f"queries/{cohort}.bin").write_bytes(struct.pack("<IIb", 1, 1, 0))
                    output = root / f"{cohort}-{epoch}.npy"
                    np.save(output, np.array([121], dtype="<i8"))
                    thresholds[f"{cohort}:{epoch}"] = str(output)
                insert, delete = root / "trace/insert-001.u32", root / "trace/delete-001.u32"
                insert.write_bytes(struct.pack("<II", 1, 10))
                delete.write_bytes(struct.pack("<II", 1, 9))
                (root / "trace/schedule.tsv").write_text(f"{json.dumps(str(insert))}\t{json.dumps(str(delete))}\n")
                shared["thresholds"] = thresholds
                for name, value in shared.items():
                    driver.task(root, name, lambda _, value=value: value)
                build = {"engine": "spfresh", "index": "initial-index", "posting_page_limit": 4}
                driver.task(root, "spfresh-build", lambda _: build)
                task_name = "spfresh-a2-r0-32-updates-0-1epochs"
                if recover_command:
                    (root / "source-queries.bin").write_bytes(struct.pack("<IIbbb", 3, 1, 0, 0, 1))
                    np.save(root / "queries/source-rows.npy", np.array([0, 1], dtype="<u4"))

                    def ground_truth(attempt, *args):
                        output = attempt / "union.gt.bin"
                        output.write_bytes(struct.pack("<II12I12f", 1, 12, *range(12), *([0] * 12)))
                        return {"path": str(output)}

                    with mock.patch.object(driver, "build_ground_truth", side_effect=ground_truth):
                        shared["milestones"] = driver.prepare_milestones(root, config, shared, {1: 1})
                    task_name += f"-milestones{shared['milestones']['id']}"

                def native_run(argv, attempt, *args, **kwargs):
                    driver.write_json(attempt / "command.json", {"argv": list(map(str, argv))})
                    native = attempt / "native"
                    native.mkdir()
                    neighbors = struct.pack("<II", 1, 10) + b"".join(
                        struct.pack("<If", i, i * i) for i in range(10))
                    (native / "hits.bin").write_bytes(neighbors)
                    records = [
                        {"kind": "query", "epoch": 0, "cohort": "replay", "query_count": 1, "neighbors": "hits.bin"},
                        {"kind": "mixed", "epoch": 1, "insert_count": 1, "delete_count": 1, "live_count": 10,
                         "query_qps": 123},
                        {"kind": "query", "epoch": 1, "cohort": "replay", "query_count": 1, "neighbors": "hits.bin"},
                        {"kind": "query", "epoch": 1, "cohort": "end", "query_count": 1,
                         "neighbors": "missing.bin" if recover_command else "hits.bin", "query_qps": 456},
                    ]
                    if recover_command:
                        self.assertEqual(argv[argv.index("--milestone-queries") + 1],
                                         shared["milestones"]["schedule"])
                        (native / "milestone-hits.bin").write_bytes(struct.pack("<II", 1, 10) + b"".join(
                            struct.pack("<If", i, (i - 1) ** 2) for i in range(10)))
                        records.insert(2, {"kind": "query", "epoch": 1, "cohort": "milestone", "query_count": 1,
                                           "neighbors": "milestone-hits.bin", "query_qps": 234})
                    else:
                        self.assertNotIn("--milestone-queries", argv)
                    (native / "events.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records))
                    driver.write_json(native / "complete.json", {"mode": "replay", "version": 1})

                with mock.patch.object(driver, "copy_spfresh"), \
                        mock.patch.object(driver, "run_process", side_effect=native_run), \
                        mock.patch.object(driver, "finish_trial",
                                          side_effect=ValueError("returned ID deleted or not yet inserted")):
                    with self.assertRaisesRegex(ValueError, "returned ID deleted"):
                        driver.trial(root, config, shared, build, 32, "updates", runtime_pages=4)

                with mock.patch.object(driver, "run_process") as process, mock.patch.object(driver, "copy_spfresh") as copy_index:
                    if recover_command:
                        with mock.patch.object(sys, "stdout", io.StringIO()) as output:
                            self.assertEqual(driver.main(["recover", "--root", str(root)]), 0)
                        summary = json.loads(output.getvalue())
                        self.assertEqual(summary["recovered"], 1, summary["errors"])
                    else:
                        driver.trial(root, config, shared, build, 32, "updates", runtime_pages=4)
                    process.assert_not_called()
                    copy_index.assert_not_called()
                result = driver.read_json(root / "tasks" / task_name / "done.json")
                before, mixed, *milestones, replay, end = result["rows"]
                self.assertEqual(before["recall_at_10"], 1.)
                self.assertEqual(mixed["query_qps"], 123)
                self.assertEqual(mixed["append_threads"], 2)
                self.assertEqual(mixed["reassign_threads"], 0)
                self.assertEqual(mixed["reassign_pool"], "shared")
                self.assertEqual(replay.get("recall_at_10"), .9, replay.get("scoring_error"))
                self.assertEqual(replay["neighbor_inactive"], 1)
                self.assertEqual(replay["scoring_status"], "degraded")
                self.assertEqual(end["query_qps"], 456)
                if recover_command:
                    milestone, = milestones
                    self.assertEqual(milestone["scored_cohort"], "milestone-001")
                    self.assertEqual(milestone["milestone_recall_at_10"], .9)
                    self.assertEqual(milestone["neighbor_distance_mismatches"], 0)
                    self.assertEqual(end["scoring_status"], "unavailable")
                    self.assertNotIn("recall_at_10", end)
                else:
                    self.assertEqual(milestones, [])
                    self.assertEqual(end["end_recall_at_10"], .9)
                self.assertTrue((Path(result["recovered_from"]) / "failure.json").exists())
                with (root / "results.csv").open(newline="") as stream:
                    failures = [row for row in csv.DictReader(stream) if row["failure"]]
                self.assertEqual([row["failure_recovered"] for row in failures], ["True"])

    def test_spfresh_failure_never_starts_ivf(self):
        config = {"profile": {"spfresh": {"irns": [32]}}}
        with mock.patch.object(driver, "prepare", return_value={}), \
                mock.patch.object(driver, "build_spfresh", return_value={}), \
                mock.patch.object(driver, "run_engine", side_effect=ValueError("SP failed")), \
                mock.patch.object(driver, "build_pq") as pq:
            with self.assertRaisesRegex(ValueError, "SP failed"):
                driver.run_all(Path("unused"), config)
            pq.assert_not_called()

    def test_both_spfresh_variants_finish_before_pq_and_ivf(self):
        config = {"profile": {"spfresh": {"irns": [32, 128]}, "ivf": {"grids": {"400000": [64]}}}}
        events = []
        original = {"engine": "spfresh", "index": "original", "exclude_head": True}
        def build_sp(root, config, shared, exclude_head=True, head_build=None):
            if not exclude_head:
                self.assertIs(head_build, original)
            events.append(("build-spfresh", exclude_head))
            return original if exclude_head else {
                "engine": "spfresh", "index": "including-head", "exclude_head": False}
        def run(root, config, shared, build, grid, cleanup):
            events.append(("run", build["engine"], build.get("exclude_head")))
        with mock.patch.object(driver, "prepare", return_value={}), \
                mock.patch.object(driver, "build_spfresh", side_effect=build_sp), \
                mock.patch.object(driver, "run_engine", side_effect=run), \
                mock.patch.object(driver, "build_pq", side_effect=lambda *args: events.append(("pq",))), \
                mock.patch.object(driver, "build_ivf", side_effect=lambda *args: (
                    events.append(("build-ivf",)) or {"engine": "ivf", "nlist": 400000})):
            driver.run_all(Path("unused"), config)
        self.assertEqual(events, [("build-spfresh", True), ("run", "spfresh", True),
                                  ("build-spfresh", False), ("run", "spfresh", False),
                                  ("pq",), ("build-ivf",), ("run", "ivf", None)])
        events.clear()
        with mock.patch.object(driver, "prepare", return_value={}), \
                mock.patch.object(driver, "build_spfresh", side_effect=build_sp), \
                mock.patch.object(driver, "run_engine", side_effect=[None, ValueError("false variant failed")]), \
                mock.patch.object(driver, "build_pq") as pq:
            with self.assertRaisesRegex(ValueError, "false variant failed"):
                driver.run_all(Path("unused"), config)
            pq.assert_not_called()

    def test_spfresh_variants_have_independent_trials_reports_and_result_identity(self):
        for table3 in (False, True):
            with self.subTest(table3=table3), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                config = {"profile": driver.read_json(driver.PRESET), "table3_workers": table3,
                          "tools": {"spfresh_spacev": "unused"}}
                config["profile"]["selection"]["validation_repeats"] = 1
                config["profile"]["spfresh"]["runtime_posting_page_limits"] = [4, 5]
                shared = {name: {"path": str(root)} for name in ("inputs", "queries", "trace")}
                (root / "schedule.tsv").write_text('"insert" "delete"\n' * 50)
                true_build = {"engine": "spfresh", "index": "original"}
                false_build = {"engine": "spfresh", "index": "including-head", "exclude_head": False,
                               "posting_page_limit": 4}
                before = copy.deepcopy(config)
                def collect(native, mode, cohort, shared, config, metadata):
                    return [metadata]
                with mock.patch.object(driver, "copy_spfresh", side_effect=lambda source, dest: dest) as copies, \
                        mock.patch.object(driver, "run_process") as process, \
                        mock.patch.object(driver, "collect_native", side_effect=collect):
                    for build in (true_build, false_build):
                        driver.run_engine(root, config, shared, build, [32, 128], False)
                    for build in (true_build, false_build):
                        driver.run_engine(root, config, shared, build, [32, 128], False)
                self.assertEqual(process.call_count, 6)  # One validation and two updates per variant.
                commands = [call.args[0] for call in process.call_args_list]
                self.assertEqual([command[command.index("--posting-pages") + 1] for command in commands],
                                 [4, 4, 5] * 2)
                self.assertEqual([call.args[0] for call in copies.call_args_list],
                                 ["original"] * 3 + ["including-head"] * 3)
                for build in (true_build, false_build):
                    group = driver.trial_group(config, build)
                    update_group = driver.trial_group(config, build, updates=True)
                    exclude_head = build.get("exclude_head", True)
                    self.assertEqual(driver.read_json(root / f"tasks/{group}/selection.json")["selected"],
                                      [{"effort": 32}])
                    rows = [driver.read_json(path)["rows"][0]
                            for path in (root / "tasks").glob("spfresh-*/done.json")]
                    rows = [row for row in rows if row["exclude_head"] == exclude_head]
                    self.assertEqual(len(rows), 3)
                    for row in rows:
                        prefix = update_group if row["phase"] == "updates" else group
                        self.assertTrue(row["configuration_id"].startswith(prefix + "-"))
                    self.assertTrue(all(row["posting_page_limit"] == 4 for row in rows))
                    updates = sorted((row for row in rows if row["phase"] == "updates"),
                                     key=lambda row: row["runtime_posting_page_limit"])
                    self.assertEqual([row["runtime_posting_page_limit"] for row in updates], [4, 5])
                    self.assertFalse(updates[0]["configuration_id"].endswith("-runpages5"))
                    self.assertTrue(updates[1]["configuration_id"].endswith("-runpages5"))
                    self.assertTrue(Path(updates[1]["artifacts"]).parents[1].name.endswith("-runpages5"))
                self.assertEqual(config, before)

    def test_export_labels_legacy_spfresh_rows_true_without_rewriting_markers(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            legacy = {"rows": [{"engine": "spfresh", "effort": 32}]}
            driver.task(root, "spfresh-32-tuning-0", lambda _: legacy)
            driver.task(root, "spfresh-excludehead-false-32-tuning-0",
                        lambda _: {"rows": [{"engine": "spfresh", "effort": 32, "exclude_head": False}]})
            driver.task(root, "ivf-400000-64-tuning-0",
                        lambda _: {"rows": [{"engine": "ivf", "effort": 64}]})
            driver.export_results(root)
            with (root / "results.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(sorted(row["exclude_head"] for row in rows if row["engine"] == "spfresh"),
                             ["False", "True"])
            self.assertEqual(next(row for row in rows if row["engine"] == "ivf")["exclude_head"], "")
            self.assertTrue(all(row["runtime_posting_page_limit"] == "4"
                                for row in rows if row["engine"] == "spfresh"))
            self.assertEqual(driver.read_json(root / "tasks/spfresh-32-tuning-0/done.json"), legacy)

    def test_selection_is_fastest_measured_and_deduplicated(self):
        points = [{"effort": effort, "rows": [{"recall_at_10": recall, "query_qps": qps}]}
                  for effort, recall, qps in ((32, .89, 100), (64, .96, 50), (96, .97, 40))]
        result = driver.select_points(points, [.9, .95, .99])
        self.assertEqual(result, {"selected": [{"effort": 64, "targets": [.9, .95]}],
                                  "missed": [.99]})

    def test_selected_config_has_one_update_trajectory(self):
        config = {"profile": {"selection": {"targets": [.9, .95], "validation_repeats": 1}},
                  "tune_spfresh": True}
        def trial(root, config, shared, build, effort, phase, *args, **kwargs):
            return {"effort": effort, "rows": [{"recall_at_10": .96, "query_qps": 1}]}
        with tempfile.TemporaryDirectory() as temporary:
            with mock.patch.object(driver, "trial", side_effect=trial) as run:
                driver.run_engine(Path(temporary), config, {}, {"engine": "spfresh"}, [64], False)
            phases = [call.args[5] for call in run.call_args_list]
            self.assertEqual(phases, ["tuning", "validation", "updates"])

    def test_default_ivf_updates_match_spfresh_including_background(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            profile = driver.read_json(driver.PRESET)
            self.assertEqual(profile["resources"]["query_threads"], 2)
            self.assertNotIn("mutation_threads", profile["resources"])
            # Previously prepared roots' shared foreground count is no longer
            # the matching policy: SPFresh's two background workers count too.
            del profile["resources"]["query_threads"]
            profile["resources"]["mutation_threads"] = 2
            config = {"profile": profile, "tools": {"ivf_spacev": "unused"}}
            shared = {name: {"path": str(root)} for name in ("inputs", "queries", "trace")}
            (root / "schedule.tsv").write_text('"insert" "delete"\n' * profile["workload"]["epochs"])
            with mock.patch.object(driver, "run_process") as process, \
                    mock.patch.object(driver, "collect_native", return_value=[]):
                driver.trial(root, config, shared, {"engine": "ivf", "index": "unused",
                                                   "nlist": 300000}, 64, "updates")
            command = process.call_args.args[0]
            self.assertEqual(command[command.index("--query-threads") + 1], 2)
            self.assertEqual(command[command.index("--insert-threads") + 1], 3)
            self.assertEqual(command[command.index("--delete-threads") + 1], 1)
            self.assertNotIn("--mutation-threads", command)
            self.assertEqual(command[command.index("--mode") + 1], "replay")

    def test_added_grid_effort_recomputes_selection(self):
        config = {"profile": {"selection": {"targets": [.9, .95], "validation_repeats": 1}},
                  "tune_spfresh": True}
        def trial(root, config, shared, build, effort, phase, *args, **kwargs):
            return {"effort": effort, "rows": [{"recall_at_10": .96, "query_qps": effort}]}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with mock.patch.object(driver, "trial", side_effect=trial):
                driver.run_engine(root, config, {}, {"engine": "spfresh"}, [64], False)
                driver.run_engine(root, config, {}, {"engine": "spfresh"}, [64, 96], False)
            report = driver.read_json(root / "tasks/spfresh/selection.json")
            self.assertEqual(report["selected"][0]["effort"], 96)
            self.assertFalse((root / "tasks/spfresh-complete").exists())

    def test_table3_selection_does_not_overwrite_default_selection(self):
        config = {"profile": {"selection": {"targets": [.9, .95], "validation_repeats": 1}},
                  "tune_spfresh": True}
        def trial(root, config, shared, build, effort, phase, *args, **kwargs):
            workers = driver.query_workers(config)
            qps = effort if workers == 8 else -effort
            return {"effort": effort, "rows": [{"recall_at_10": .96, "query_qps": qps}]}
        for engine in ("spfresh", "ivf"):
            with self.subTest(engine=engine), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                build = {"engine": engine, "nlist": 400000}
                override = dict(config, table3_workers=True)
                with mock.patch.object(driver, "trial", side_effect=trial):
                    driver.run_engine(root, config, {}, build, [32, 64], False)
                    driver.run_engine(root, override, {}, build, [32, 64], False)
                for settings, effort in ((config, 32), (override, 64)):
                    group = driver.trial_group(settings, build)
                    self.assertEqual(driver.read_json(root / f"tasks/{group}/selection.json")
                                     ["selected"][0]["effort"], effort)

    def test_table3_budgets_include_background_and_leave_frozen_config_unchanged(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = {"profile": driver.read_json(driver.PRESET)}
            driver.write_json(root / "experiment.json", config)
            with mock.patch.object(driver, "run_all") as run, \
                    mock.patch.object(driver, "export_results"), \
                    mock.patch.object(sys, "stdout", io.StringIO()):
                self.assertEqual(driver.main(["run", "--root", str(root), "--epochs", "50",
                                              "--table3-workers"]), 0)
            effective = run.call_args.args[1]
            self.assertEqual(driver.query_workers(config), 2)
            self.assertEqual(driver.query_workers(effective), 8)
            for engine in ("spfresh", "ivf"):
                self.assertEqual(sum(driver.update_workers(effective, engine).values()), 7)
                self.assertEqual(sum(driver.update_workers(config, engine).values()), 4)
            self.assertEqual(driver.update_workers(config, "spfresh"), {
                "insert_threads": 1, "delete_threads": 1, "append_threads": 2, "reassign_threads": 0})
            self.assertEqual(driver.update_workers(effective, "spfresh"), {
                "insert_threads": 3, "delete_threads": 1, "append_threads": 3, "reassign_threads": 0})
            self.assertEqual(driver.update_workers(effective, "ivf"), {
                "insert_threads": 6, "delete_threads": 1, "append_threads": 0, "reassign_threads": 0})
            self.assertEqual(driver.read_json(root / "experiment.json"), config)

    def test_spfresh_defaults_to_irn_32_without_tuning_in_both_worker_modes(self):
        for table3 in (False, True):
            with self.subTest(table3=table3), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                config = {"profile": driver.read_json(driver.PRESET), "table3_workers": table3}
                before = copy.deepcopy(config)
                spfresh = config["profile"]["spfresh"]
                build = {"engine": "spfresh", "posting_page_limit": spfresh["posting_page_limit"]}
                report = root / "tasks" / driver.trial_group(config, build) / "selection.json"
                report.parent.mkdir(parents=True)
                # A prior selection or grid must not override the fixed start.
                report.write_text('{"selected":[{"effort":192}],"missed":[]}\n')
                with mock.patch.object(driver, "trial", return_value={}) as run, \
                        mock.patch.object(driver, "select_points") as select:
                    driver.run_engine(root, config, {}, build, [48, 64, 96, 192], True)
                select.assert_not_called()
                validation = [(32, "validation", None)] * config["profile"]["selection"]["validation_repeats"]
                updates = [(32, "updates", pages) for pages in spfresh["runtime_posting_page_limits"]]
                self.assertEqual([(call.args[4], call.args[5], call.kwargs.get("runtime_pages"))
                                  for call in run.call_args_list], validation + updates)
                self.assertEqual(driver.read_json(report), {
                    "selected": [{"effort": 32}], "source": "fixed-initial"})
                self.assertEqual(config, before)

    def test_spfresh_tuning_flag_is_runtime_only_and_off_by_default(self):
        for tune in (False, True):
            with self.subTest(tune=tune), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                config = {"profile": driver.read_json(driver.PRESET)}
                driver.write_json(root / "experiment.json", config)
                command = ["run", "--root", str(root)]
                if tune:
                    command.append("--tune-spfresh")
                with mock.patch.object(driver, "run_all") as run, \
                        mock.patch.object(driver, "export_results"), \
                        mock.patch.object(sys, "stdout", io.StringIO()):
                    self.assertEqual(driver.main(command), 0)
                self.assertEqual(run.call_args.args[1].get("tune_spfresh", False), tune)
                self.assertEqual(driver.read_json(root / "experiment.json"), config)

    def test_spfresh_runtime_posting_pages_use_saved_json_or_default(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            profile = driver.read_json(driver.PRESET)
            del profile["spfresh"]["runtime_posting_page_limits"]
            profile["selection"]["validation_repeats"] = 0
            config = {"profile": profile}
            build = {"engine": "spfresh"}

            def run_all(root, config, cleanup):
                driver.run_engine(root, config, {}, build, [32], cleanup)

            for saved_limits, expected in ((None, [5]), ([4], [4]), ([4, 6], [4, 6])):
                with self.subTest(saved_limits=saved_limits):
                    if saved_limits is not None:
                        profile["spfresh"]["runtime_posting_page_limits"] = saved_limits
                    (root / "experiment.json").write_text(json.dumps(config), encoding="utf-8")
                    with mock.patch.object(driver, "trial") as trial, \
                            mock.patch.object(driver, "run_all", side_effect=run_all):
                        self.assertEqual(driver.main(["run", "--root", str(root)]), 0)
                    self.assertEqual([call.kwargs["runtime_pages"] for call in trial.call_args_list], expected)
                    self.assertEqual(driver.read_json(root / "experiment.json"), config)

    def test_ivf_still_tunes_without_spfresh_tuning_flag(self):
        config = {"profile": driver.read_json(driver.PRESET)}
        def trial(root, config, shared, build, effort, phase, *args, **kwargs):
            return {"effort": effort, "rows": [{"recall_at_10": .96, "query_qps": effort}]}
        with tempfile.TemporaryDirectory() as temporary:
            with mock.patch.object(driver, "trial", side_effect=trial) as run:
                driver.run_engine(Path(temporary), config, {},
                                  {"engine": "ivf", "nlist": 400000}, [64, 96], False)
            self.assertEqual([(call.args[4], call.args[5]) for call in run.call_args_list],
                             [(64, "tuning"), (96, "tuning"),
                              (96, "validation"), (96, "updates")])

    def test_table3_trials_use_explicit_pools_separate_tasks_and_metadata(self):
        for engine in ("spfresh", "ivf"):
            for phase in ("tuning", "validation", "updates"):
                with self.subTest(engine=engine, phase=phase), tempfile.TemporaryDirectory() as temporary:
                    root = Path(temporary)
                    baseline_config = {"profile": driver.read_json(driver.PRESET),
                                       "tools": {engine + "_spacev": "unused"}}
                    baseline_config["profile"]["workload"]["epochs"] = 50
                    config = dict(baseline_config, table3_workers=True)
                    before = copy.deepcopy(baseline_config)
                    shared = {name: {"path": str(root)} for name in ("inputs", "queries", "trace")}
                    (root / "schedule.tsv").write_text('"insert" "delete"\n' * 50)
                    build = {"engine": engine, "index": "initial-index", "nlist": 400000}
                    updates = phase == "updates"
                    if engine == "spfresh" and updates:
                        old_result = {"effort": 64, "rows": []}
                        legacy_tasks = ("spfresh-64-updates-0-50epochs",
                                        "spfresh-8search-a1-r2-64-updates-0-50epochs-i3-d1")
                        for name in legacy_tasks:
                            driver.task(root, name, lambda _: old_result)
                    def collect(native, mode, cohort, shared, config, metadata):
                        return [metadata]
                    with mock.patch.object(driver, "copy_spfresh", side_effect=lambda source, dest: dest), \
                            mock.patch.object(driver, "run_process") as process, \
                            mock.patch.object(driver, "collect_native", side_effect=collect):
                        baseline = driver.trial(root, baseline_config, shared, build, 64, phase)
                        result = driver.trial(root, config, shared, build, 64, phase)
                        self.assertEqual(driver.trial(root, config, shared, build, 64, phase), result)
                        self.assertEqual(driver.trial(root, baseline_config, shared, build, 64, phase), baseline)
                    self.assertEqual(process.call_count, 2)
                    self.assertEqual(baseline_config, before)
                    self.assertEqual(baseline["rows"][0]["query_threads"], 2)
                    self.assertEqual(baseline["rows"][0]["update_threads"], 4)
                    command = process.call_args.args[0]
                    pools = driver.update_workers(config, engine, updates=updates)
                    self.assertEqual(command[command.index("--query-threads") + 1], 8)
                    for name in ("insert_threads", "delete_threads"):
                        flag = "--" + name.replace("_", "-")
                        self.assertEqual(command[command.index(flag) + 1], pools[name])
                    if engine == "spfresh":
                        self.assertEqual(command[command.index("--append-threads") + 1], 3 if updates else 1)
                        self.assertEqual(command[command.index("--reassign-threads") + 1], 0 if updates else 2)
                        if updates:
                            baseline_command = process.call_args_list[0].args[0]
                            self.assertEqual(baseline_command[baseline_command.index("--append-threads") + 1], 2)
                            self.assertEqual(baseline_command[baseline_command.index("--reassign-threads") + 1], 0)
                            for name in legacy_tasks:
                                self.assertEqual(driver.read_json(root / "tasks" / name / "done.json"), old_result)
                    else:
                        self.assertNotIn("--append-threads", command)
                        self.assertNotIn("--reassign-threads", command)
                    row = result["rows"][0]
                    self.assertEqual(row["update_threads"], 7)
                    self.assertEqual(row["mutation_threads"], 4 if engine == "spfresh" else 7)
                    self.assertEqual(row["worker_profile"], "table3")
                    for name, count in pools.items():
                        self.assertEqual(row[name], count)
                    group = "ivf-400000-8search"
                    if engine == "spfresh":
                        group = "spfresh-8search-a3-r0" if updates else "spfresh-8search-a1-r2"
                    suffix = ("-50epochs-i3-d1" if engine == "spfresh" else
                              "-50epochs-i6-d1") if phase == "updates" else ""
                    self.assertTrue((root / f"tasks/{group}-64-{phase}-0{suffix}/done.json").exists())

    def test_default_ivf_reuses_static_but_not_old_two_worker_updates(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = {"profile": driver.read_json(driver.PRESET), "tools": {"ivf_spacev": "unused"}}
            config["profile"]["workload"]["epochs"] = 50
            shared = {name: {"path": str(root)} for name in ("inputs", "queries", "trace")}
            (root / "schedule.tsv").write_text('"insert" "delete"\n' * 50)
            tuning = {"effort": 64, "rows": [{"phase": "tuning"}]}
            old_update = {"effort": 64, "rows": [{"mutation_threads": 2}]}
            driver.task(root, "ivf-400000-64-tuning-0", lambda _: tuning)
            driver.task(root, "ivf-400000-64-updates-0-50epochs", lambda _: old_update)
            build = {"engine": "ivf", "index": "initial-index", "nlist": 400000}
            with mock.patch.object(driver, "run_process") as process, \
                    mock.patch.object(driver, "collect_native", side_effect=lambda *args: [args[-1]]):
                self.assertEqual(driver.trial(root, config, shared, build, 64, "tuning"), tuning)
                update = driver.trial(root, config, shared, build, 64, "updates")
            process.assert_called_once()
            self.assertEqual(update["rows"][0]["update_threads"], 4)
            self.assertEqual(driver.read_json(root / "tasks/ivf-400000-64-updates-0-50epochs/done.json"),
                             old_update)
            self.assertTrue((root / "tasks/ivf-400000-64-updates-0-50epochs-i3-d1/done.json").exists())

    def test_shared_inputs_and_gt_reused_but_longer_trace_is_fresh(self):
        for depth in (10, 20):
            with self.subTest(depth=depth), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                pilot, full = root / "pilot", root / "full"
                pilot.mkdir()
                profile = {"dataset": {"base_count": 10, "candidate_count": 10},
                           "workload": {"epochs": 2, "per_epoch": 2, "trace_seed": 51,
                                        "barriers": [0, 1, 2]},
                           "gt_depth": 10, "resources": {"build_threads": 7}}
                driver.write_json(pilot / "experiment.json", {"profile": profile})
                for name in ("inputs", "queries", "gt"):
                    driver.task(pilot, name, lambda _, name=name: {"path": f"cached-{name}"})
                old_trace = pilot / "trace"
                driver.make_trace(old_trace, 10, 10, 2, 2, 51)
                driver.task(pilot, "trace", lambda _: {"path": str(old_trace)})
                new_profile = copy.deepcopy(profile)
                new_profile["workload"].update(epochs=5, barriers=[0, 1, 5])
                new_profile["gt_depth"] = depth
                config = {"profile": new_profile, "inputs_from": str(pilot), "tools": {"gt": "unused"}}
                real_task = driver.task
                def task(directory, name, operation, **kwargs):
                    return {"fresh": True} if name == "thresholds" else real_task(
                        directory, name, operation, **kwargs)
                with mock.patch.object(driver, "task", side_effect=task), \
                        mock.patch.object(driver, "available_cpus", return_value=13), \
                        mock.patch.object(driver, "run_process") as process, \
                        mock.patch.object(driver, "materialize_pools") as pools, \
                        mock.patch.object(driver, "materialize_queries") as queries:
                    shared = driver.prepare(full, config)
                pools.assert_not_called()
                queries.assert_not_called()
                self.assertEqual(shared["inputs"]["path"], "cached-inputs")
                self.assertEqual(shared["queries"]["path"], "cached-queries")
                self.assertEqual(shared["thresholds"], {"fresh": True})
                new_trace = Path(shared["trace"]["path"])
                self.assertNotEqual(new_trace, old_trace)
                self.assertTrue((new_trace / "insert-005.u32").exists())
                for epoch in (1, 2):
                    for kind in ("insert", "delete"):
                        name = f"{kind}-{epoch:03}.u32"
                        self.assertEqual((new_trace / name).read_bytes(), (old_trace / name).read_bytes())
                if depth == 10:
                    process.assert_not_called()
                    self.assertEqual(shared["gt"]["path"], "cached-gt")
                else:
                    self.assertEqual(process.call_args.kwargs["blas_threads"], 13)
                    self.assertEqual(process.call_args.kwargs["worker_threads"], 13)
                    command = process.call_args.args[0]
                    self.assertEqual(command[command.index("--num_threads") + 1], 13)
                    self.assertNotEqual(shared["gt"]["path"], "cached-gt")

    def test_spfresh_build_records_posting_header(self):
        config = {"profile": {"resources": {"build_threads": 1}, "spfresh": {}},
                  "tools": {"ssdserving": "unused"}}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            def build(command, attempt, config, **kwargs):
                self.assertEqual(command[:3], ["taskset", "-c", "0-63"])
                self.assertEqual(kwargs["worker_threads"], 64)
                index = attempt / "index"
                ini = driver.ini_config()
                ini.read(index / "build.ini")
                for section in ("SelectHead", "BuildHead", "BuildSSDIndex"):
                    self.assertEqual(ini[section]["NumberOfThreads"], "64")
                self.assertEqual(ini["BuildSSDIndex"]["ExcludeHead"], "true")
                (index / "head_index").mkdir()
                (index / "head_index/indexloader.ini").write_text("[Index]\nValueType=Int8\n")
                (index / "SsdInfoFile").write_bytes(struct.pack("<II", 42, 1))
            with mock.patch.object(driver, "build_allocation", return_value=(["taskset", "-c", "0-63"], 64)), \
                    mock.patch.object(driver, "run_process", side_effect=build):
                result = driver.build_spfresh(root, config, {"inputs": {"path": str(root)}})
            self.assertEqual(result["actual_postings"], 42)
            self.assertEqual(result["posting_info_columns"], 1)
            self.assertEqual(result["target_head_ratio"], .1)
            self.assertEqual(result["build_threads"], 64)
            self.assertIs(result["exclude_head"], True)

    def test_false_build_reuses_legacy_true_head_but_not_postings_or_build_task(self):
        config = {"profile": {"resources": {}, "spfresh": {}}, "tools": {"ssdserving": "unused"}}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            original = root / "original"
            (original / "head_index").mkdir(parents=True)
            (original / "head_index/indexloader.ini").write_text(
                f"[Index]\nValueType=Int8\nIndexDirectory={original}/head_index\n")
            (original / "head_index/graph.bin").write_bytes(b"same routing graph")
            (original / "KVDatabase").mkdir()
            (original / "KVDatabase/original").write_text("do not copy or change")
            (original / "SPTAGHeadVectorIDs.bin").write_bytes(b"retain true mapping")
            legacy = {"engine": "spfresh", "index": str(original)}
            driver.task(root, "spfresh-build", lambda _: legacy)
            shared = {"inputs": {"path": str(root)}}
            def build(command, attempt, config, **kwargs):
                index = attempt / "index"
                ini = driver.ini_config()
                ini.read(index / "build.ini")
                self.assertEqual(ini["BuildSSDIndex"]["ExcludeHead"], "false")
                self.assertEqual(ini["SelectHead"]["isExecute"], "false")
                self.assertEqual(ini["BuildHead"]["isExecute"], "false")
                self.assertEqual(ini["BuildSSDIndex"]["NumberOfThreads"], "64")
                self.assertEqual((index / "head_index/graph.bin").read_bytes(), b"same routing graph")
                self.assertNotIn(str(original), (index / "head_index/indexloader.ini").read_text())
                self.assertFalse((index / "KVDatabase").exists())
                self.assertFalse((index / "SPTAGHeadVectorIDs.bin").exists())
                (index / "SsdInfoFile").write_bytes(struct.pack("<II", 42, 1))
            with mock.patch.object(driver, "build_allocation", return_value=([], 64)), \
                    mock.patch.object(driver, "run_process", side_effect=build) as process:
                true_build = driver.build_spfresh(root, config, shared)
                self.assertIs(true_build["exclude_head"], True)
                false_build = driver.build_spfresh(root, config, shared, exclude_head=False,
                                                   head_build=true_build)
                self.assertEqual(driver.build_spfresh(root, config, shared, exclude_head=False,
                                                      head_build=true_build), false_build)
            process.assert_called_once()
            self.assertIs(false_build["exclude_head"], False)
            self.assertEqual(false_build["head_index_from"], str(original))
            self.assertEqual(driver.read_json(root / "tasks/spfresh-build/done.json"), legacy)
            self.assertTrue((root / "tasks/spfresh-build-excludehead-false/done.json").exists())
            loader = driver.ini_config()
            loader.read(Path(false_build["index"]) / "indexloader.ini")
            self.assertEqual(loader["BuildSSDIndex"]["ExcludeHead"], "false")
            self.assertEqual((original / "SPTAGHeadVectorIDs.bin").read_bytes(), b"retain true mapping")
            self.assertEqual((original / "KVDatabase/original").read_text(), "do not copy or change")

    def test_ivf_build_uses_nproc_and_its_own_affinity_including_old_roots(self):
        for cpus in (None, "0-63"):
            with self.subTest(cpus=cpus), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                # Old prepared roots have only the shared 20-thread setting.
                config = {"profile": {"resources": {"build_threads": 20}},
                          "tools": {"ivf_build": "unused"}}
                if cpus:
                    config["build_cpus"] = cpus
                shared = {"inputs": {"path": str(root)}}
                with mock.patch.dict(driver.os.environ, {"OMP_NUM_THREADS": "2", "OMP_THREAD_LIMIT": "2"}), \
                        mock.patch.object(driver.subprocess, "check_output", return_value="64\n") as nproc, \
                        mock.patch.object(driver, "run_process") as process:
                    result = driver.build_ivf(root, config, shared, {"prefix": "pq"}, 400000)
                    again = driver.build_ivf(root, config, shared, {"prefix": "pq"}, 400000)
                affinity = ["taskset", "-c", cpus] if cpus else []
                self.assertEqual(nproc.call_args.args[0], affinity + ["nproc"])
                self.assertNotIn("OMP_NUM_THREADS", nproc.call_args.kwargs["env"])
                self.assertNotIn("OMP_THREAD_LIMIT", nproc.call_args.kwargs["env"])
                command = process.call_args.args[0]
                self.assertEqual(command[:len(affinity)], affinity)
                self.assertEqual(command[command.index("--build_threads") + 1], 64)
                self.assertEqual(process.call_args.kwargs["worker_threads"], 64)
                self.assertEqual(result["build_threads"], 64)
                self.assertEqual(again, result)
                self.assertEqual(nproc.call_count, 1)
                self.assertEqual(process.call_count, 1)
        self.assertNotIn("build_threads", driver.read_json(driver.PRESET)["resources"])

    def test_run_build_affinity_does_not_rewrite_frozen_profile(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = {"profile": {"resources": {"build_threads": 20}}}
            driver.write_json(root / "experiment.json", config)
            with mock.patch.object(driver, "run_all") as run, \
                    mock.patch.object(driver, "export_results"), \
                    mock.patch.object(sys, "stdout", io.StringIO()):
                self.assertEqual(driver.main(["run", "--root", str(root),
                                              "--build-cpus", "0-63", "--epochs", "50"]), 0)
            self.assertEqual(run.call_args.args[1]["build_cpus"], "0-63")
            self.assertEqual(run.call_args.args[1]["run_epochs"], 50)
            self.assertEqual(driver.read_json(root / "experiment.json"), config)

    def test_run_horizon_keeps_original_config_and_filters_barriers(self):
        config = {"profile": {"workload": {"epochs": 100,
                                           "barriers": [0, 1, 5, 10, 25, 50, 75, 100]}},
                  "label": "spacev100m", "run_epochs": 50}
        before = copy.deepcopy(config)
        shorter = driver.run_horizon(config)
        self.assertEqual(shorter["profile"]["workload"],
                         {"epochs": 50, "barriers": [0, 1, 5, 10, 25, 50]})
        self.assertEqual(shorter["label"], "spacev100m-50-epochs")
        self.assertEqual(config, before)
        config["run_epochs"] = 100
        self.assertIs(driver.run_horizon(config), config)
        for invalid in (0, 101):
            config["run_epochs"] = invalid
            with self.assertRaisesRegex(ValueError, "prepared horizon"):
                driver.run_horizon(config)

    def test_shortened_horizon_derives_only_missing_end_threshold(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "combined.bin").write_bytes(struct.pack("<II", 40, 1) +
                                                 np.arange(40, dtype=np.int8).tobytes())
            (root / "all.bin").write_bytes(struct.pack("<II", 3, 1) + bytes(3))
            trace = root / "trace"
            driver.make_trace(trace, 20, 20, 2, 4, 51)
            shared = {"inputs": {"path": str(root)},
                      "queries": {"path": str(root), "identity": {"cohorts": {
                          name: {"offset": i, "count": 1}
                          for i, name in enumerate(("tuning", "replay", "end"))}}},
                      "trace": {"path": str(trace)}, "gt": {"path": "cached-union-gt"}}
            known = {key: f"cached-{key}" for key in
                     ("tuning:0", "replay:0", "replay:1", "replay:2", "replay:4", "end:4")}
            profile = {"dataset": {"base_count": 20},
                       "workload": {"epochs": 2, "barriers": [0, 1, 2]}}
            attempt = root / "thresholds-2"
            attempt.mkdir()
            with mock.patch.object(driver, "gt_planes",
                                   return_value=(np.tile(np.arange(40), (3, 1)), None)), \
                    mock.patch.object(driver, "exact_thresholds", wraps=driver.exact_thresholds) as exact:
                paths = driver.make_thresholds(attempt, shared, profile, known)
            self.assertEqual(exact.call_count, 1)
            exact.reset_mock()  # Release recorded memmap arguments before Windows cleanup.
            for key, value in known.items():
                self.assertEqual(paths[key], value)
            active = list(driver.live_masks(trace, 20, 40, 2))[-1][1]
            expected = int(np.flatnonzero(active)[9]) ** 2
            np.testing.assert_array_equal(np.load(paths["end:2"]), [expected])
            self.assertNotIn("end:2", known)

    def test_shortened_update_uses_prefix_and_distinct_task_but_reuses_tuning(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            profile = driver.read_json(driver.PRESET)
            profile["workload"].update(epochs=100, barriers=[0, 1, 5, 10, 25, 50, 75, 100])
            config = {"profile": profile, "label": "spacev100m", "run_epochs": 50,
                      "tools": {"ivf_spacev": "unused"}}
            shorter = driver.run_horizon(config)
            shared = {name: {"path": str(root)} for name in ("inputs", "queries", "trace")}
            original = "".join(f'"insert-{i}" "delete-{i}"\n' for i in range(1, 101))
            (root / "schedule.tsv").write_text(original)
            legacy = {"effort": 64, "rows": [{"trajectory_epochs": 100, "epoch": 100}]}
            tuning = {"effort": 64, "rows": [{"phase": "tuning", "epoch": 0}]}
            driver.task(root, "ivf-400000-64-updates-0-i3-d1", lambda _: legacy)
            driver.task(root, "ivf-400000-64-tuning-0", lambda _: tuning)
            build = {"engine": "ivf", "index": "unchanged-index", "nlist": 400000}
            def run(command, *args, **kwargs):
                schedule = Path(command[command.index("--schedule") + 1])
                self.assertNotEqual(schedule, root / "schedule.tsv")
                self.assertEqual(schedule.read_text(), "".join(original.splitlines(keepends=True)[:50]))
                self.assertEqual(command[command.index("--barriers") + 1], "0,1,5,10,25,50")
            def collect(native, mode, cohort, shared, config, metadata):
                return [dict(metadata, epoch=50, label=config["label"])]
            with mock.patch.object(driver, "run_process", side_effect=run) as process, \
                    mock.patch.object(driver, "collect_native", side_effect=collect):
                result = driver.trial(root, shorter, shared, build, 64, "updates")
                self.assertEqual(driver.trial(root, shorter, shared, build, 64, "updates"), result)
                self.assertEqual(driver.trial(root, config, shared, build, 64, "updates"), legacy)
                self.assertEqual(driver.trial(root, shorter, shared, build, 64, "tuning"), tuning)
            self.assertEqual(process.call_count, 1)
            self.assertEqual(result["rows"][0]["trajectory_epochs"], 50)
            self.assertEqual(result["rows"][0]["label"], "spacev100m-50-epochs")
            self.assertEqual((root / "schedule.tsv").read_text(), original)
            self.assertTrue((root / "tasks/ivf-400000-64-updates-0-50epochs-i3-d1/done.json").exists())

    def test_shortened_run_reuses_original_preparation_and_caches_end_threshold(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = {"profile": {"workload": {"epochs": 100, "barriers": [0, 50, 100]},
                                   "spfresh": {"irns": [32]}, "ivf": {"grids": {}}},
                      "label": "spacev100m", "run_epochs": 50}
            shared = {"thresholds": {"end:100": "cached-end-100"}}
            with mock.patch.object(driver, "prepare", return_value=shared) as prepare, \
                    mock.patch.object(driver, "make_thresholds", return_value={"end:50": "new-end-50"}) as thresholds, \
                    mock.patch.object(driver, "build_spfresh", return_value={"engine": "spfresh"}), \
                    mock.patch.object(driver, "build_pq", return_value={}), \
                    mock.patch.object(driver, "run_engine") as run:
                driver.run_all(root, config)
                driver.run_all(root, config)
            self.assertEqual(thresholds.call_count, 1)
            self.assertEqual(thresholds.call_args.args[2]["workload"]["epochs"], 50)
            self.assertEqual(thresholds.call_args.args[3], shared["thresholds"])
            prepare.assert_called_with(root, config)
            self.assertEqual(run.call_args.args[1]["profile"]["workload"]["epochs"], 50)
            self.assertEqual(config["profile"]["workload"]["epochs"], 100)
            self.assertEqual(shared["thresholds"], {"end:100": "cached-end-100"})

    def test_blas_threads_are_optional_and_default_to_one(self):
        config = {"profile": {"resources": {"build_timeout_s": 5, "build_threads": 7}}}
        command = [sys.executable, "-c",
                   "import os; print(os.environ['MKL_NUM_THREADS'], os.environ['OPENBLAS_NUM_THREADS'])"]
        for threads in (None, 7):
            with tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                kwargs = {} if threads is None else {"blas_threads": threads}
                with mock.patch.object(sys, "stderr", io.StringIO()):
                    driver.run_process(command, root, config, **kwargs)
                expected = 1 if threads is None else threads
                self.assertEqual((root / "stdout.log").read_text().strip(), f"{expected} {expected}")

    def test_gt_thread_override_reaches_openmp_and_blas(self):
        config = {"profile": {"resources": {"build_timeout_s": 5, "build_threads": 2}}}
        command = [sys.executable, "-c",
                   "import os; print(*(os.environ[k] for k in "
                   "('OMP_NUM_THREADS', 'OMP_THREAD_LIMIT', 'MKL_NUM_THREADS', "
                   "'OPENBLAS_NUM_THREADS', 'OMP_DYNAMIC', 'MKL_DYNAMIC')))"]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with mock.patch.object(sys, "stderr", io.StringIO()):
                driver.run_process(command, root, config, worker_threads=13, blas_threads=13)
            self.assertEqual((root / "stdout.log").read_text().strip(), "13 13 13 13 FALSE FALSE")

    def test_available_cpus_respects_affinity(self):
        with mock.patch.object(driver.os, "sched_getaffinity",
                               return_value={2, 4, 6, 8}, create=True):
            self.assertEqual(driver.available_cpus(), 4)

    def test_private_copy_relocates_ini_and_writes_native_owner_marker(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "initial"
            source.mkdir()
            (source / "indexloader.ini").write_text(f"[Base]\nIndexDirectory={source}\n")
            work = driver.copy_spfresh(source, root / "work-index")
            self.assertIn(str(work), (work / "indexloader.ini").read_text())
            self.assertEqual((work / ".spacev-trial").read_text(), str(root.resolve()) + "\n")
            self.assertFalse((source / ".spacev-trial").exists())

    def test_ready_handshake_and_failed_eviction(self):
        config = {"profile": {"resources": {"ready_timeout_s": 2,
                                             "build_timeout_s": 5, "build_threads": 1}}}
        command = [sys.executable, "-u", "-c",
                   "print('SPACEV_READY'); assert input() == 'START'; print('finished')"]
        for fail in (False, True):
            with tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                with mock.patch.object(driver, "evict_caches",
                                       side_effect=ValueError("drop failed") if fail else None), \
                        mock.patch.object(sys, "stderr", io.StringIO()):
                    if fail:
                        with self.assertRaisesRegex(ValueError, "drop failed"):
                            driver.run_process(command, root, config, ready=True)
                    else:
                        driver.run_process(command, root, config, ready=True)
                self.assertEqual("finished" in (root / "stdout.log").read_text(), not fail)

    def test_native_trajectory_ignores_old_timeout_after_start(self):
        config = {"profile": {"resources": {"native_timeout_s": 43200,
                                            "ready_timeout_s": 2, "build_timeout_s": 5}}}
        command = [sys.executable, "-u", "-c",
                   "print('SPACEV_READY'); assert input() == 'START'; print('finished')"]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with mock.patch.object(driver.time, "monotonic", return_value=0) as clock:
                def evict(*args):
                    clock.return_value = 1_000_000  # Beyond the old 12h trajectory limit.
                with mock.patch.object(driver, "evict_caches", side_effect=evict), \
                        mock.patch.object(sys, "stderr", io.StringIO()):
                    driver.run_process(command, root, config, ready=True)
            self.assertIn("finished", (root / "stdout.log").read_text())
            self.assertIsNone(driver.read_json(root / "command.json")["timeout_s"])

    def test_startup_and_build_deadlines_remain(self):
        config = {"profile": {"resources": {"ready_timeout_s": .1, "build_timeout_s": .1}}}
        command = [sys.executable, "-u", "-c", "input()"]  # Wait without emitting READY.
        for ready in (False, True):
            with self.subTest(ready=ready), tempfile.TemporaryDirectory() as temporary:
                with mock.patch.object(driver, "evict_caches") as evict, \
                        mock.patch.object(sys, "stderr", io.StringIO()):
                    with self.assertRaises(TimeoutError):
                        driver.run_process(command, Path(temporary), config, ready=ready)
                evict.assert_not_called()


if __name__ == "__main__":
    unittest.main()
