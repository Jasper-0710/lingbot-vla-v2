"""Dependency/import regressions; no real data, service calls or model loading.

Run in the data-processing environment:
    python -m unittest discover -s tests -p 'test_data_pipeline_dependencies.py' -v
"""
import importlib.machinery
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch


PIPELINE_DIR = Path(__file__).resolve().parents[1] / 'src/vla_data_process'
sys.path.insert(0, str(PIPELINE_DIR))
import aloha_pipeline as pipeline
import run_pipeline as runner
sys.path.pop(0)


class DetectionToolsImportTest(unittest.TestCase):
    def setUp(self):
        self.name = 'aloha_detection_tools'
        previous = sys.modules.pop(self.name, None)

        def restore():
            sys.modules.pop(self.name, None)
            if previous is not None:
                sys.modules[self.name] = previous

        self.addCleanup(restore)
        self.loader = Mock()
        self.loader.create_module.return_value = None
        spec = importlib.machinery.ModuleSpec(self.name, self.loader)
        patcher = patch.object(pipeline.importlib.util, 'spec_from_file_location', return_value=spec)
        self.make_spec = patcher.start()
        self.addCleanup(patcher.stop)

    def test_repeated_missing_dependency_reports_original_error_not_attribute_error(self):
        error = ModuleNotFoundError("No module named 'openai'", name='openai')

        def fail(module):
            self.assertIs(sys.modules[self.name], module)
            module.partially_initialized = True
            raise error

        self.loader.exec_module.side_effect = fail
        for _ in range(2):
            with self.assertRaises(ModuleNotFoundError) as caught:
                pipeline.detection_tools()
            self.assertIs(caught.exception, error)
            self.assertNotIn(self.name, sys.modules)
        self.assertEqual(self.loader.exec_module.call_count, 2)

    def test_failed_import_can_retry_then_cache_success(self):
        self.loader.exec_module.side_effect = ModuleNotFoundError('missing dependency')
        with self.assertRaises(ModuleNotFoundError):
            pipeline.detection_tools()

        handler = object()

        def succeed(module):
            self.assertIs(sys.modules[self.name], module)
            module.DetectionHandler = handler

        self.loader.exec_module.side_effect = succeed
        module = pipeline.detection_tools()
        self.assertIs(module.DetectionHandler, handler)
        self.assertIs(pipeline.detection_tools(), module)
        self.assertEqual(self.loader.exec_module.call_count, 2)

    def test_non_import_error_and_interrupt_also_remove_partial_module(self):
        for error in (RuntimeError('broken module'), KeyboardInterrupt()):
            with self.subTest(error=type(error).__name__):
                self.loader.exec_module.side_effect = error
                with self.assertRaises(type(error)) as caught:
                    pipeline.detection_tools()
                self.assertIs(caught.exception, error)
                self.assertNotIn(self.name, sys.modules)


class AnnotationPreflightTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='pipeline-dependencies-')
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.source = self.root / 'raw'
        self.episode = self.source / 'PP_T001/take-01'
        info = self.episode / 'raw/meta/info.json'
        info.parent.mkdir(parents=True)
        info.write_text('{}\n')
        self.output = self.root / 'processed'
        self.config = {'input': str(self.source), 'output': str(self.output)}
        self.error = ModuleNotFoundError("No module named 'openai'", name='openai')

    def test_missing_dependency_fails_before_any_stage_or_output_write(self):
        with patch.object(pipeline, 'detection_tools', side_effect=self.error), \
                patch.object(runner, 'run_stage') as stage:
            with self.assertRaises(RuntimeError) as caught:
                runner.run(self.config)
        self.assertIs(caught.exception.__cause__, self.error)
        message = str(caught.exception)
        self.assertIn(sys.executable, message)
        self.assertIn('No module named', message)
        self.assertIn('src/vla_data_process/requirements.txt', message)
        stage.assert_not_called()
        self.assertFalse(self.output.exists())
        self.assertEqual((self.episode / 'raw/meta/info.json').read_text(), '{}\n')

    def test_missing_dependency_leaves_existing_resume_progress_untouched(self):
        self.output.mkdir()
        progress = self.output / 'pipeline_progress.json'
        original = b'{"status":"interrupted","last_completed":{"phase":"split"}}\n'
        progress.write_bytes(original)
        with patch.object(pipeline, 'detection_tools', side_effect=self.error):
            with self.assertRaises(RuntimeError):
                runner.run(self.config)
        self.assertEqual(progress.read_bytes(), original)
        self.assertEqual(list(self.output.iterdir()), [progress])

    def test_successful_preflight_precedes_all_stages(self):
        events = []

        def stage(phase, argv):
            events.append(phase)
            return 0

        with patch.object(pipeline, 'detection_tools', side_effect=lambda: events.append('preflight')), \
                patch.object(runner, 'run_stage', side_effect=stage):
            self.assertEqual(runner.run(self.config), 0)
        self.assertEqual(events, ['preflight', 'split', 'pickup', 'release'])
        self.assertEqual(pipeline.read_json(self.output / 'pipeline_progress.json')['status'], 'completed')

    def test_single_annotation_stage_checks_before_touching_episode(self):
        marker = self.episode / 'split_complete.json'
        annotation = self.episode / 'annotation.json'
        marker.write_text('{}\n')
        annotation.write_text('{"keep":"existing annotation"}\n')
        for phase in ('pickup', 'release'):
            with self.subTest(phase=phase), \
                    patch.object(pipeline, 'detection_tools', side_effect=self.error), \
                    patch.object(pipeline, 'Episode') as episode:
                with self.assertRaises(RuntimeError):
                    pipeline.main(phase, ['--input', str(self.source), '--overwrite'])
                episode.assert_not_called()
                self.assertEqual(annotation.read_text(), '{"keep":"existing annotation"}\n')
                self.assertFalse((self.source / f'{phase}_report.json').exists())


if __name__ == '__main__':
    unittest.main()
