# Import the libs
import numpy as np
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import torch

#%% Data processing object
class DataProcessing:
    def __init__(self, data_path: str, target_col: str):
        """
        Initializes the DataProcessing object.

        Args:
            data_path (str): Path to the CSV file containing the dataset.
            target_col (str): Name of the target column in the dataset.
        """
        self.data_path = Path(data_path)
        self.target_col = target_col
        self.df = self.load_data()
    
    def load_data(self) -> pd.DataFrame:
        """
        Loads the dataset from the CSV file.

        Returns:
            pd.DataFrame: Loaded dataset.
        """
        if not self.data_path.exists():
            raise FileNotFoundError(f"The file {self.data_path} does not exist.")
        
        df = pd.read_csv(self.data_path)
        print(f"Data loaded successfully with shape: {df.shape}")
        return df
    
    def preprocess_data(self) -> pd.DataFrame:
        """
        Preprocesses the dataset by handling missing values and encoding categorical variables.

        Returns:
            pd.DataFrame: Preprocessed dataset.
        """
        # Handle missing values
        self.df.fillna(method='ffill', inplace=True)
        
        # Encode categorical variables
        categorical_cols = self.df.select_dtypes(include=['object']).columns
        self.df = pd.get_dummies(self.df, columns=categorical_cols, drop_first=True)
        
        print("Data preprocessing completed.")
        return self.df
    
    def get_features_and_target(self) -> tuple:
        """
        Splits the dataset into features and target variable.

        Returns:
            tuple: Features (X) and target (y).
        """
        if self.target_col not in self.df.columns:
            raise ValueError(f"Target column '{self.target_col}' not found in the dataframe.")
        
        X = self.df.drop(columns=[self.target_col])
        y = self.df[self.target_col]
        
        print(f"Features and target variable separated. Features shape: {X.shape}, Target shape: {y.shape}")
        return X, y
    
    def to_tensor(self, X: pd.DataFrame, y: pd.Series) -> tuple:
        """
        Converts features and target variable to PyTorch tensors.

        Args:
            X (pd.DataFrame): Features.
            y (pd.Series): Target variable.

        Returns:
            tuple: Features and target as PyTorch tensors.
        """
        X_tensor = torch.tensor(X.values, dtype=torch.float32)
        y_tensor = torch.tensor(y.values, dtype=torch.float32)

