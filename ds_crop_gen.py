import slicer
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.mixture import GaussianMixture
from scipy.stats import norm
from scipy.ndimage import distance_transform_edt
import os 
from pathlib import Path

class IntensityThresholdEstimator:
    def __init__(self, num_components=2, contamination=0.05):
        self.num_components = num_components
        self.contamination = contamination

    def _merge_segmentations(self, segmentations):
        merged = np.zeros_like(segmentations[0], dtype=bool)
        for s in segmentations:
            merged = np.logical_or(merged, s)
        return merged

    def fit_gmm(self, vol_arr, segmentations):
        merged_mask = self._merge_segmentations(segmentations)
        hus = vol_arr[merged_mask]

        iso_forest = IsolationForest(contamination=self.contamination, random_state=0)
        iso_forest.fit(hus.reshape(-1, 1))
        inliers = iso_forest.predict(hus.reshape(-1, 1)) == 1
        hus = hus[inliers]

        gm = GaussianMixture(n_components=self.num_components, random_state=0)
        gm.fit(hus.reshape(-1, 1))

        means = gm.means_.flatten()
        vars_ = gm.covariances_.reshape(self.num_components, -1)

        mdc_index = np.argmax(means)
        non_mdc_index = np.argmin(means)

        mdc_mean = means[mdc_index]
        mdc_var = vars_[mdc_index][0]

        non_mdc_mean = means[non_mdc_index]
        non_mdc_var = vars_[non_mdc_index][0]

        threshold = None
        label = gm.predict([[non_mdc_mean - 1]])[0]
        for i in range(int(non_mdc_mean), int(mdc_mean)):
            new_label = gm.predict([[i]])[0]
            if new_label != label:
                threshold = i
                break


        return {
            "gm": gm,
            "means": means,
            "variances": vars_,
            "threshold": threshold,
            "mdc": {"mean": mdc_mean, "var": mdc_var},
            "non_mdc": {"mean": non_mdc_mean, "var": non_mdc_var},
        }

    def find_threshold(self, vol_array, segmentations, is_aorta=False):

        result = self.fit_gmm(vol_array, segmentations)
        means = result["means"]
        variances = result["variances"]

        mu1_index = np.argmin(means)
        mu2_index = np.argmax(means)

        seg_mask = self._merge_segmentations(segmentations)
        voxels = vol_array[seg_mask]

        n_bins = 100 if is_aorta else 50
        hist_counts, bin_edges = np.histogram(voxels, bins=n_bins)

        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
        between = (bin_centers > means[mu1_index]) & (bin_centers < means[mu2_index])
        between_indices = np.where(between)[0]

        if len(between_indices) == 0:
            raise ValueError("No bins found between GMM component means.")

        min_bin_idx = between_indices[np.argmin(hist_counts[between])]
        threshold = int(bin_centers[min_bin_idx])


        return {
            "threshold": threshold,
            "mu1_mean": means[mu1_index],
            "mu1_var": variances[mu1_index][0],
            "mu2_mean": means[mu2_index],
            "mu2_var": variances[mu2_index][0],
            "gmm": result["gm"],
        }

def get_gmm(volume_np,ivc_mask,aorta_mask):

    estimator = IntensityThresholdEstimator()
    gmm_out = estimator.fit_gmm(
        volume_np,
        segmentations=[ivc_mask, aorta_mask]
    )

    return gmm_out


def get_anchor_map(gmm_out, roi_volume_np, mask):
    # ensure mask is boolean
    mask_bool = mask.astype(bool)

    # create mask of lumen above threshold only inside aorta
    lumen_calc_mask = np.zeros_like(roi_volume_np, dtype=bool)
    lumen_calc_mask[mask_bool] = roi_volume_np[mask_bool] > gmm_out["threshold"]

    return lumen_calc_mask

def normalize_ct_scan(volume_data, non_mdc_mean, non_mdc_var):
    L = non_mdc_mean
    lambda_l = non_mdc_mean - 2 * np.sqrt(non_mdc_var)
    W = -2 * (lambda_l - L)

    normalized = (volume_data - (L - W / 2)) / W
    return np.clip(normalized, 0.0, 1.0)

def compute_confidence_map(volume, means, vars_, low_idx, high_idx, eps=1e-8):

    mu1, mu2 = float(means[low_idx]), float(means[high_idx])
    var1, var2 = float(vars_[low_idx]), float(vars_[high_idx])

    # global confidence
    C_g = 1.0 - np.exp(-((mu1 - mu2) ** 2) / (2.0 * (var1 + var2)))

    pdf1 = norm.pdf(volume, loc=mu1, scale=np.sqrt(var1))
    pdf2 = norm.pdf(volume, loc=mu2, scale=np.sqrt(var2))

    # Posterior probability of thrombus
    posterior1 = np.divide(pdf1, pdf1 + pdf2 + eps)

    # local confidence
    pdf1_normalized = pdf1 / (np.max(pdf1) + eps) 
    C_l = posterior1 * pdf1_normalized

  
    confidence_map = C_g * C_l

    return confidence_map

def compute_p_shape(anchor_mask, sigma_spatial=10.0):
    dist = distance_transform_edt(~anchor_mask)
    p_shape = np.exp(-(dist ** 2) / (2.0 * sigma_spatial ** 2))
    return p_shape.astype(np.float32)

def z_crop(arr, z_start, z_end):
    
    assert 0 <= z_start < z_end <= arr.shape[0], "Invalid Z crop indices"
    return arr[z_start:z_end, :, :]

