import os
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PCBDefects.components.data_ingestion import DataIngestion
from PCBDefects.components.data_validation import DataValidation
from PCBDefects.components.model_trainer import ModelTrainer
from PCBDefects.entity.artifacts_entity import DataIngestionArtifact
from PCBDefects.pipeline.training_pipeline import TrainPipeline


class ComponentTests(unittest.TestCase):
    def test_ingestion_extracts_archive_into_feature_store(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            archive_path = root / "dataset.zip"
            feature_store = root / "feature_store"
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr("data.yaml", "path: .\n")

            config = SimpleNamespace(feature_store_file_path=str(feature_store))

            extracted_path = DataIngestion(config).extract_zip_file(str(archive_path))

            self.assertEqual(Path(extracted_path), feature_store)
            self.assertEqual((feature_store / "data.yaml").read_text(), "path: .\n")

    def test_validation_rejects_a_feature_store_with_a_missing_required_entry(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            feature_store = root / "feature_store"
            feature_store.mkdir()
            for directory in ("train", "test", "valid"):
                (feature_store / directory).mkdir()

            config = SimpleNamespace(
                required_file_list=["train", "test", "valid", "data.yaml"],
                data_validation_dir=str(root / "validation"),
                valid_status_file_dir=str(root / "validation" / "status.txt"),
            )
            artifact = DataIngestionArtifact("unused.zip", str(feature_store))

            status = DataValidation(artifact, config).validate_all_files_exist()

            self.assertFalse(status)
            self.assertIn("data.yaml", Path(config.valid_status_file_dir).read_text())

    def test_validation_accepts_required_entries_when_extra_files_are_present(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            feature_store = root / "feature_store"
            feature_store.mkdir()
            for directory in ("train", "test", "valid"):
                (feature_store / directory).mkdir()
            (feature_store / "data.yaml").write_text("path: .\n")
            (feature_store / "README.txt").write_text("dataset notes")

            config = SimpleNamespace(
                required_file_list=["train", "test", "valid", "data.yaml"],
                data_validation_dir=str(root / "validation"),
                valid_status_file_dir=str(root / "validation" / "status.txt"),
            )
            artifact = DataIngestionArtifact("unused.zip", str(feature_store))

            status = DataValidation(artifact, config).validate_all_files_exist()

            self.assertTrue(status)

    def test_validation_does_not_overwrite_an_existing_root_archive(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            feature_store = root / "feature_store"
            feature_store.mkdir()
            for name in ("train", "test", "valid"):
                (feature_store / name).mkdir()
            (feature_store / "data.yaml").write_text("path: .\n")
            downloaded_archive = root / "download" / "data.zip"
            downloaded_archive.parent.mkdir()
            downloaded_archive.write_bytes(b"downloaded archive")
            existing_archive = root / "data.zip"
            existing_archive.write_bytes(b"my existing file")
            config = SimpleNamespace(
                required_file_list=["train", "test", "valid", "data.yaml"],
                data_validation_dir=str(root / "validation"),
                valid_status_file_dir=str(root / "validation" / "status.txt"),
            )
            original_directory = Path.cwd()
            try:
                os.chdir(root)
                artifact = DataValidation(
                    DataIngestionArtifact(str(downloaded_archive), str(feature_store)),
                    config,
                ).initiate_data_validation()
            finally:
                os.chdir(original_directory)

            self.assertTrue(artifact.validation_status)
            self.assertEqual(existing_archive.read_bytes(), b"my existing file")

    def test_trainer_uses_the_python_api_and_copies_the_best_weights(self):
        class FakeYOLO:
            def __init__(self, weights):
                self.weights = weights

            def train(self, **kwargs):
                weights_path = Path(kwargs["project"]) / kwargs["name"] / "weights"
                weights_path.mkdir(parents=True)
                (weights_path / "best.pt").write_text("trained weights")

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            archive_path = root / "download" / "data.zip"
            archive_path.parent.mkdir()
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr("data.yaml", "path: .\n")

            existing_archive = root / "data.zip"
            existing_archive.write_bytes(b"my existing file")
            prior_dataset = root / "artifacts" / "model_trainer" / "dataset"
            prior_dataset.mkdir(parents=True)
            (prior_dataset / "keep.txt").write_text("keep")

            config = SimpleNamespace(
                model_trainer_dir=str(root / "artifacts" / "model_trainer"),
                weight_name="yolo26n.pt",
                batch_size=2,
                no_epochs=1,
            )
            original_directory = Path.cwd()
            try:
                os.chdir(root)
                with patch.dict(sys.modules, {"ultralytics": SimpleNamespace(YOLO=FakeYOLO)}):
                    artifact = ModelTrainer(
                        config,
                        DataIngestionArtifact(str(archive_path), str(root / "feature_store")),
                    ).initiate_model_trainer()
            finally:
                os.chdir(original_directory)

            self.assertEqual(Path(artifact.trained_model_file_path).read_text(), "trained weights")
            self.assertTrue(archive_path.exists())
            self.assertEqual(existing_archive.read_bytes(), b"my existing file")
            self.assertEqual((prior_dataset / "keep.txt").read_text(), "keep")

    def test_pipeline_passes_the_ingested_archive_to_trainer(self):
        artifact = DataIngestionArtifact("download/data.zip", "feature_store")
        pipeline = TrainPipeline()
        with patch("PCBDefects.pipeline.training_pipeline.ModelTrainer") as trainer_class:
            pipeline.start_model_trainer(artifact)
        self.assertIs(trainer_class.call_args.kwargs["data_ingestion_artifact"], artifact)


if __name__ == "__main__":
    unittest.main()
