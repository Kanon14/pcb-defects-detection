import sys
import zipfile
import logging
from pathlib import Path

from PCBDefects.exception import AppException
from PCBDefects.entity.config_entity import DataIngestionConfig
from PCBDefects.entity.artifacts_entity import DataIngestionArtifact


logger = logging.getLogger(__name__)


class DataIngestion:
    """
    This class handles the data ingestion process, including downloading the dataset 
    from a specified URL, extracting the downloaded zip file, and preparing it for 
    further processing.
    """
    
    def __init__(self, data_ingestion_config: DataIngestionConfig = DataIngestionConfig()):
        """
        Constructor for the DataIngestion class.
        
        :param data_ingestion_config: Configuration for data ingestion including 
                                      download URL and directory paths.
        """
        try:
            self.data_ingestion_config = data_ingestion_config
        except Exception as e:
           raise AppException(e, sys)
        
        
    def download_data(self) -> str:
        """
        Downloads the dataset from a specified URL to a local directory.

        :return: Path to the downloaded zip file.
        :raises AppException: If an error occurs during the download process.
        """
        try:
            dataset_url = self.data_ingestion_config.data_download_url
            download_directory = Path(self.data_ingestion_config.data_ingestion_dir)
            download_directory.mkdir(parents=True, exist_ok=True)
            zip_file_path = download_directory / "data.zip"
            logger.info("Downloading data from %s into %s", dataset_url, zip_file_path)

            try:
                import gdown
            except ImportError as error:
                raise ImportError("Data ingestion requires the 'gdown' package.") from error

            downloaded_file = gdown.download(
                url=dataset_url,
                output=str(zip_file_path),
                fuzzy=True,
            )
            if not downloaded_file or not zip_file_path.is_file():
                raise FileNotFoundError(f"Dataset download did not create {zip_file_path}")

            logger.info("Downloaded data into %s", zip_file_path)
            return str(zip_file_path)
        
        except Exception as e:
            raise AppException(e, sys)
        
        
    def extract_zip_file(self, zip_file_path: str) -> str:
        """
        Extracts the downloaded zip file into a specified directory.
        
        :param zip_file_path: Path to the zip file to be extracted.
        :return: Path to the directory where files are extracted.
        :raises AppException: If an error occurs during the extraction process.
        """
        try:
            feature_store_path = Path(self.data_ingestion_config.feature_store_file_path)
            feature_store_path.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zip_file_path, 'r') as zip_ref:
                feature_store_root = feature_store_path.resolve()
                for archive_member in zip_ref.infolist():
                    member_path = (feature_store_root / archive_member.filename).resolve()
                    if member_path != feature_store_root and feature_store_root not in member_path.parents:
                        raise ValueError(f"Unsafe ZIP member: {archive_member.filename}")
                zip_ref.extractall(feature_store_path)
            logger.info("Extracted zip file %s into %s", zip_file_path, feature_store_path)
            
            return str(feature_store_path)
        
        except Exception as e:
            raise AppException(e, sys)
        
        
    def initiate_data_ingestion(self) -> DataIngestionArtifact:
        """
        Orchestrates the data ingestion process by downloading and extracting the dataset.
        
        :return: DataIngestionArtifact containing paths to the zip file and extracted data directory.
        :raises AppException: If an error occurs during the data ingestion process.
        """
        logger.info("Entered initiate_data_ingestion method of DataIngestion class")
        try:
            zip_file_path = self.download_data()
            feature_store_path = self.extract_zip_file(zip_file_path)
            
            data_ingestion_artifact = DataIngestionArtifact(
                data_zip_file_path = zip_file_path,
                feature_store_path = feature_store_path
            )
            
            logger.info("Exited initiate_data_ingestion method of DataIngestion class")
            logger.info("Data ingestion artifact: %s", data_ingestion_artifact)
            
            return data_ingestion_artifact
        
        except Exception as e:
            raise AppException(e, sys)
