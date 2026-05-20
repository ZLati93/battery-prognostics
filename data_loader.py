import pandas as pd
import os
from typing import List, Optional, Tuple
from sklearn.model_selection import train_test_split

class DataLoader:
    """
    DataLoader for battery CSV datasets.
    
    Loads data into pandas DataFrame with methods for column selection,
    battery filtering, and train/test splitting.
    
    Example:
        loader = DataLoader('Battery_dataset.csv')
        b5_data = loader.filter_battery('B5').select_columns(['cycle', 'SOH', 'RUL'])
        train, test = b5_data.split_train_test(test_size=0.2)
    """
    
    def __init__(self, file_path: str):
        """
        Initialize and load CSV file.
        
        Args:
            file_path: Path to CSV file.
            
        Raises:
            FileNotFoundError: If file does not exist.
            ValueError: If file is empty or not CSV.
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        
        try:
            self.df = pd.read_csv(file_path)
        except pd.errors.EmptyDataError:
            raise ValueError("CSV file is empty")

        if self.df.empty:
            raise ValueError("CSV file is empty")
        
        # Ensure battery_id column exists
        if 'battery_id' not in self.df.columns:
            raise ValueError("CSV must contain 'battery_id' column")
    
    def select_columns(self, columns: List[str]) -> 'DataLoader':
        """
        Select specific columns, returning new DataLoader.
        
        Args:
            columns: List of column names to select.
            
        Returns:
            New DataLoader with selected columns.
            
        Raises:
            ValueError: If any column missing.
        """
        missing = [col for col in columns if col not in self.df.columns]
        if missing:
            raise ValueError(f"Missing columns: {missing}")
        
        return DataLoader.from_df(self.df[columns])
    
    def filter_battery(self, battery_id: str) -> 'DataLoader':
        """
        Filter data for specific battery_id.
        
        Args:
            battery_id: Battery identifier (e.g., 'B5').
            
        Returns:
            New DataLoader filtered to battery.
            
        Raises:
            ValueError: If no data for battery_id.
        """
        filtered_df = self.df[self.df['battery_id'] == battery_id]
        if filtered_df.empty:
            raise ValueError(f"No data found for battery_id: {battery_id}")
        
        return DataLoader.from_df(filtered_df)
    
    def split_train_test(self, test_size: float = 0.2, shuffle: bool = True, random_state: Optional[int] = None) -> Tuple['DataLoader', 'DataLoader']:
        """
        Split data into train/test sets.
        
        Args:
            test_size: Proportion of data for test (0.0-1.0).
            shuffle: Whether to shuffle before split.
            random_state: Random seed for reproducibility.
            
        Returns:
            Tuple of (train DataLoader, test DataLoader).
            
        Raises:
            ValueError: Invalid test_size.
        """
        if not 0 < test_size < 1:
            raise ValueError("test_size must be between 0 and 1")
        
        train_df, test_df = train_test_split(
            self.df, test_size=test_size, shuffle=shuffle, random_state=random_state
        )
        
        return DataLoader.from_df(train_df), DataLoader.from_df(test_df)
    
    @classmethod
    def from_df(cls, df: pd.DataFrame) -> 'DataLoader':
        """Create DataLoader from existing DataFrame (internal)."""
        loader = cls.__new__(cls)
        loader.df = df
        return loader
    
    def __len__(self) -> int:
        return len(self.df)
    
    def __repr__(self) -> str:
        return f"DataLoader(shape={self.df.shape}, columns={list(self.df.columns)})"

