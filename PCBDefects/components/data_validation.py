import sys
import shutil
import logging
from pathlib import Path

from PCBDefects.exception import AppException
from PCBDefects.entity.config_entity import DataValidationConfig
from PCBDefects.entity.artifacts_entity import (DataIngestionArtifact,
                                                    DataValidationArtifact)


logger = logging.getLogger(__name__)


class DataValidation:
    """
    This class handles the validation of ingested data by ensuring the required files
    are present in the specified feature store directory.
    """
    
    def __init__(
        self,
        data_ingestion_artifact: DataIngestionArtifact,
        data_validation_config: DataValidationConfig
        ):
        """
        Constructor for the DataValidation class.

        :param data_ingestion_artifact: Contains paths to the ingested data artifacts.
        :param data_validation_config: Configuration for data validation, including required files and directories.
        """
        try:
            self.data_ingestion_artifact = data_ingestion_artifact
            self.data_validation_config = data_validation_config
        except Exception as e:
            raise AppException(e, sys)
        
        
    def validate_all_files_exist(self) -> bool:
        """
        Validates if all the required files exist in the feature store directory.

        :return: Boolean indicating whether validation was successful or not.
        :raises AppException: If an error occurs during the validation process.
        """
        try:
            feature_store_path = Path(self.data_ingestion_artifact.feature_store_path)
            required_entries = set(self.data_validation_config.required_file_list)
            available_entries = {entry.name for entry in feature_store_path.iterdir()}
            missing_entries = sorted(required_entries - available_entries)
            validation_status = not missing_entries

            validation_directory = Path(self.data_validation_config.data_validation_dir)
            validation_directory.mkdir(parents=True, exist_ok=True)
            status_file = Path(self.data_validation_config.valid_status_file_dir)
            status_message = f"Validation status: {validation_status}"
            if missing_entries:
                status_message += f"\nMissing required entries: {', '.join(missing_entries)}"
            status_file.write_text(status_message, encoding="utf-8")

            return validation_status
            
        except Exception as e:
            raise AppException(e, sys)
        
        
    def initiate_data_validation(self) -> DataValidationArtifact:
        """
        Orchestrates the data validation process by checking the presence of required files.

        :return: DataValidationArtifact containing the validation status.
        :raises AppException: If an error occurs during the validation process.
        """
        logger.info("Entered initiate_data_validation method of DataValidation class")
        try:
            status = self.validate_all_files_exist()
            data_validation_artifact = DataValidationArtifact(
                validation_status=status
            )
            
            logger.info("Exited initiate_data_validation method of DataValidation class")
            logger.info("Data validation artifact: %s", data_validation_artifact)
            
            if status:
                shutil.copy2(self.data_ingestion_artifact.data_zip_file_path, Path.cwd() / "data.zip")
                
            return data_validation_artifact
        
        except Exception as e:
            raise AppException(e, sys)
