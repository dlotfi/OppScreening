import numpy as np

from .metric_base import MetricBase
from utils import NameValuePair


class ImageQualityMetric(MetricBase):
    """
    Custom metric class for evaluating image quality of generated images.
    """

    def __init__(self, name="ImageQuality"):
        super().__init__(name=name, require_binarized_pred=False)

    def reset(self):
        """Reset metric accumulation"""
        self.mse_scores = []
        self.mae_scores = []
        self.psnr_scores = []
        self.ssim_scores = []

    def accumulate(self, y_pred, y, **kwargs):
        """
        Accumulate image quality metrics.

        Args:
            y_pred: Generated CT images [B, C, H, W, D]
            y: Real CT images [B, C, H, W, D]
        """
        # Convert to numpy for metric computation
        gen_np = y_pred.detach().cpu().numpy()
        real_np = y.detach().cpu().numpy()

        batch_size = gen_np.shape[0]

        for i in range(batch_size):
            gen_img = gen_np[i]
            real_img = real_np[i]

            # MSE
            mse = np.mean((gen_img - real_img) ** 2)
            self.mse_scores.append(mse)

            # MAE
            mae = np.mean(np.abs(gen_img - real_img))
            self.mae_scores.append(mae)

            # PSNR
            if mse > 0:
                dynamic_range = (np.max(real_img) - np.min(real_img))
                if dynamic_range <= 0:
                    # Avoid log of zero if image is constant
                    psnr = 0.0
                else:
                    psnr = 20 * np.log10(dynamic_range) - 10 * np.log10(mse)
                self.psnr_scores.append(psnr)

            # SSIM (simplified version)
            ssim = self._compute_ssim(gen_img, real_img)
            self.ssim_scores.append(ssim)

    def _compute_ssim(self, img1, img2):
        """
        Simplified SSIM computation for 3D images.
        """
        # Constants for SSIM
        C1 = 0.01 ** 2
        C2 = 0.03 ** 2

        mu1 = np.mean(img1)
        mu2 = np.mean(img2)

        sigma1_sq = np.var(img1)
        sigma2_sq = np.var(img2)
        sigma12 = np.mean((img1 - mu1) * (img2 - mu2))

        ssim = ((2 * mu1 * mu2 + C1) * (2 * sigma12 + C2)) / \
               ((mu1 ** 2 + mu2 ** 2 + C1) * (sigma1_sq + sigma2_sq + C2))

        return float(ssim)

    def aggregate(self):
        """Compute final aggregated metric values"""
        if not self.mse_scores:
            return {}
        return {
            "MSE": float(np.mean(self.mse_scores)),
            "MAE": float(np.mean(self.mae_scores)),
            "PSNR": float(np.mean(self.psnr_scores)) if self.psnr_scores else 0.0,
            "SSIM": float(np.mean(self.ssim_scores)) if self.ssim_scores else 0.0
        }

    def get_name_value(self, metric_data: dict, metric_name: str = "SSIM", **kwargs) -> NameValuePair:
        if metric_name not in metric_data:
            raise ValueError(f"metric_name must be one of {list(metric_data.keys())}.")
        return NameValuePair(f"{self.name}_{metric_name}", metric_data[metric_name])

    def format_for_log(self, metric_data: dict, postfix: str = "") -> str:
        metrics_str = []
        for k, v in metric_data.items():
            metrics_str.append(f"{self.name}{postfix}_{k}: {v:.4f}")
        return "\n".join(metrics_str)

    def get_values_to_write(self, metric_data: dict, postfix: str = ""):
        scalars = []
        for k, v in metric_data.items():
            scalars.append((f"{self.name}{postfix}_{k}", v))
        return scalars
