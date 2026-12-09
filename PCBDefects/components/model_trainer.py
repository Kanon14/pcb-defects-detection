import sys
import logging
import shutil
import tempfile
import uuid
import zipfile
from pathlib import Path

from PCBDefects.exception import AppException
from PCBDefects.entity.config_entity import ModelTrainerConfig
from PCBDefects.entity.artifacts_entity import DataIngestionArtifact, ModelTrainerArtifact


logger = logging.getLogger(__name__)


class ModelTrainer:
    """
    This class handles the training of the YOLO model for object detection.
    It manages data preparation, model training, and cleanup processes.
    """
    
    def __init__(self, 
                 model_trainer_config: ModelTrainerConfig,
                 data_ingestion_artifact: DataIngestionArtifact):
        """
        Constructor for the ModelTrainer class.
        
        :param model_trainer_config: Configuration object containing training parameters like
                                     weights, batch size, and number of epochs.
        """
        self.model_trainer_config = model_trainer_config
        self.data_ingestion_artifact = data_ingestion_artifact
        
        
    def initiate_model_trainer(self) -> ModelTrainerArtifact:
        """
        Orchestrates the entire model training process, including:
        - Unzipping and preparing data
        - Training the YOLO model
        - Saving the best-trained model
        - Cleaning up temporary files

        :return: ModelTrainerArtifact containing the path to the best-trained model.
        :raises AppException: If any step of the process fails.
        """
        logger.info("Entered initiate_model_trainer method of ModelTrainer class")
        
        try:
            try:
                from ultralytics import YOLO
            except ImportError as error:
                raise ImportError("Model training requires the 'ultralytics' package.") from error

            archive_path = Path(self.data_ingestion_artifact.data_zip_file_path)
            if not archive_path.is_file():
                raise FileNotFoundError(f"Expected dataset archive at {archive_path}")

            model_trainer_dir = Path(self.model_trainer_config.model_trainer_dir)
            model_trainer_dir.mkdir(parents=True, exist_ok=True)
            run_name = f"train_{uuid.uuid4().hex[:8]}"
            run_directory = model_trainer_dir / run_name
            with tempfile.TemporaryDirectory(prefix="dataset_", dir=model_trainer_dir) as temp_dir:
                dataset_directory = Path(temp_dir)
                logger.info("Extracting %s into %s", archive_path, dataset_directory)
                with zipfile.ZipFile(archive_path, "r") as archive:
                    archive.extractall(dataset_directory)

                data_yaml_path = dataset_directory / "data.yaml"
                if not data_yaml_path.is_file():
                    raise FileNotFoundError(f"Dataset archive does not contain {data_yaml_path}")

                YOLO(self.model_trainer_config.weight_name).train(
                    data=str(data_yaml_path),
                    imgsz=640,
                    lr0=0.001,
                    batch=self.model_trainer_config.batch_size,
                    epochs=self.model_trainer_config.no_epochs,
                    project=str(model_trainer_dir),
                    name=run_name,
                    exist_ok=False,
                )

                best_model_path = run_directory / "weights" / "best.pt"
                if not best_model_path.is_file():
                    raise FileNotFoundError(f"Ultralytics did not create {best_model_path}")
                trained_model_path = model_trainer_dir / "best.pt"
                shutil.copy2(best_model_path, trained_model_path)

            model_trainer_artifact = ModelTrainerArtifact(
                trained_model_file_path=str(trained_model_path)
            )
            
            logger.info("Exited initiate_model_trainer method of ModelTrainer class")
            logger.info("Model trainer artifact: %s", model_trainer_artifact)
            
            return model_trainer_artifact
            
        except Exception as e:
            raise AppException(e, sys)
