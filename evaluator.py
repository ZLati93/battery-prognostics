import numpy as np
import warnings
from typing import Dict, Optional, Any
from sklearn.metrics import r2_score
from model_utils import rmse, mae, accuracy

class ModelEvaluator:
    """
    ModelEvaluator computes key metrics (RMSE, MAE, Accuracy, R2), generates reports,
    and raises warnings if performance below configurable thresholds.
    
    Designed for battery ML models (SOH/RUL regression primary; accuracy for classification).
    Compatible with trainer.py metrics dicts.
    
    Example:
        evaluator = ModelEvaluator(model_name="SOH", rmse_threshold=0.05)
        metrics = evaluator.evaluate_model(y_test, y_pred, battery_id="B0005")
        print(metrics['report'])
    """

    def __init__(
        self,
        rmse_threshold: float = 0.05,
        mae_threshold: float = 0.03,
        accuracy_threshold: float = 0.80,
        r2_threshold: float = 0.70,
        model_name: str = "Model",
        model_type: str = "regression"  # 'regression' or 'classification'
    ):
        self.rmse_threshold = rmse_threshold
        self.mae_threshold = mae_threshold
        self.accuracy_threshold = accuracy_threshold
        self.r2_threshold = r2_threshold
        self.model_name = model_name
        self.model_type = model_type
    
    def compute_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> Dict[str, float]:
        """
        Compute standard metrics.
        
        Args:
            y_true, y_pred: Ground truth and predictions (numpy arrays).
        
        Returns:
            Dict with 'rmse', 'mae', 'accuracy', 'r2'.
        """
        return {
            'rmse': rmse(y_true, y_pred),
            'mae': mae(y_true, y_pred),
            'accuracy': accuracy(y_true, y_pred),
            'r2': r2_score(y_true, y_pred)
        }
    
    def check_performance(self, metrics: Dict[str, float]) -> bool:
        """
        Check if metrics meet thresholds. Warns if poor.
        
        Args:
            metrics: Dict from compute_metrics.
        
        Returns:
            True if pass, False if fail.
        """
        failed = []
        if metrics['rmse'] > self.rmse_threshold:
            failed.append(f"RMSE {metrics['rmse']:.4f} > {self.rmse_threshold}")
        if metrics['mae'] > self.mae_threshold:
            failed.append(f"MAE {metrics['mae']:.4f} > {self.mae_threshold}")
        if self.model_type == 'classification' and metrics['accuracy'] < self.accuracy_threshold:
            failed.append(f"Accuracy {metrics['accuracy']:.4f} < {self.accuracy_threshold}")
        if metrics['r2'] < self.r2_threshold:
            failed.append(f"R2 {metrics['r2']:.4f} < {self.r2_threshold}")
        
        if failed:
            msg = f"Poor performance in {self.model_name}: {'; '.join(failed)}"
            warnings.warn(msg, UserWarning)
            return False
        return True
    
    def generate_report(
        self,
        metrics: Dict[str, float],
        battery_id: str = "",
        model_type: str = ""
    ) -> str:
        """
        Generate formatted evaluation report.
        
        Args:
            metrics: Dict from compute_metrics.
            battery_id: Optional battery identifier.
            model_type: SOH/RUL/etc.
        
        Returns:
            Multi-line report string.
        """
        status = "PASS" if self.check_performance(metrics) else "FAIL"
        bat_info = f"Battery {battery_id} " if battery_id else ""
        type_info = f"{model_type} " if model_type else ""
        
        report_lines = [
            f"=== {self.model_name} Evaluation Report ===",
            f"{bat_info}{type_info}Status: {status}",
            "",
            "Metrics:",
            f"  RMSE: {metrics['rmse']:.4f} (thresh: {self.rmse_threshold})",
            f"  MAE:  {metrics['mae']:.4f} (thresh: {self.mae_threshold})"
        ]
        if self.model_type == 'classification':
            report_lines.append(f"  Accuracy: {metrics['accuracy']:.4f} (thresh: {self.accuracy_threshold})")
        report_lines += [
            f"  R2:   {metrics['r2']:.4f} (thresh: {self.r2_threshold})",
            "",
            "=" * 50
        ]
        return "\n".join(report_lines)
    
    def evaluate_model(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        battery_id: str = "",
        model_type: str = "regression"
    ) -> Dict[str, Any]:
        """
        Full evaluation pipeline: compute -> check -> report.
        
        Args:
            y_true, y_pred: Arrays.
            battery_id, model_type: Context for report.
        
        Returns:
            {'metrics': Dict, 'status': 'pass'/'fail', 'report': str}
        """
        metrics = self.compute_metrics(y_true, y_pred)
        status = "pass" if self.check_performance(metrics) else "fail"
        report = self.generate_report(metrics, battery_id, model_type)
        
        return {
            'metrics': metrics,
            'status': status,
            'report': report
        }

if __name__ == "__main__":
    # Demo with dummy regression data (SOH-like)
    print("Demo: ModelEvaluator for SOH model")
    
    np.random.seed(42)  # Reproducible
    y_true = np.array([0.95, 0.92, 0.88, 0.85, 0.82])
    y_pred_good = y_true * 0.98 + np.random.normal(0, 0.01, 5)
    y_pred_poor = y_true * 0.85 + np.random.normal(0, 0.06, 5)
    
    evaluator = ModelEvaluator(model_name="SOH", rmse_threshold=0.03)
    
    print("=== GOOD PERFORMANCE ===")
    result_good = evaluator.evaluate_model(y_true, y_pred_good, battery_id="B0005", model_type="SOH")
    print(result_good['report'])
    
    print("=== POOR PERFORMANCE (WARNING) ===")
    result_poor = evaluator.evaluate_model(y_true, y_pred_poor, battery_id="B0006", model_type="SOH")
    print(result_poor['report'])
    
    print("Demo complete. evaluator.py ready for use!")

