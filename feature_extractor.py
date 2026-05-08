"""
Feature extraction module for lung nodule analysis.
Implements comprehensive radiomic and semantic feature extraction.
"""
import numpy as np
import cv2
import pywt
from typing import Dict, List, Tuple, Optional, Union
from skimage import feature, measure, filters, exposure, morphology
from skimage.segmentation import clear_border, watershed
from skimage.morphology import disk, ball, opening, closing, erosion, dilation, convex_hull_image
from skimage.feature import greycomatrix, greycoprops, local_binary_pattern
from scipy import ndimage as ndi
from scipy.stats import skew, kurtosis, entropy
import pandas as pd

class LungNoduleFeatureExtractor:
    """Extracts comprehensive features from lung nodule images."""
    
    def __init__(self):
        self.feature_names = []
    
    def extract_all_features(self, image: np.ndarray, mask: Optional[np.ndarray] = None, 
                          patient_data: Optional[Dict] = None) -> Dict[str, float]:
        """Extract comprehensive set of features from lung nodule image.
        
        Args:
            image: Input grayscale or RGB image
            mask: Binary mask of the nodule (if available)
            patient_data: Dictionary containing patient metadata
            
        Returns:
            Dictionary of extracted features
        """
        features = {}
        
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image.astype(np.float32)
        
        # Normalize the image
        gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        
        # Preprocess image
        processed = self._preprocess_image(gray)
        
        # If no mask provided, try to segment the nodule
        if mask is None:
            mask = self._segment_nodule(processed)
        
        # Extract features if mask is valid
        if mask is not None and np.any(mask):
            # 1. Basic intensity features
            features.update(self._extract_intensity_features(gray, mask))
            
            # 2. Texture features
            features.update(self._extract_texture_features(processed, mask))
            
            # 3. Shape features
            features.update(self._extract_shape_features(mask))
            
            # 4. Wavelet features
            features.update(self._extract_wavelet_features(gray, mask))
            
            # 5. Edge and margin features
            features.update(self._extract_edge_features(processed, mask))
            
            # 6. Fractal and complexity features
            features.update(self._extract_fractal_features(mask))
            
            # 7. 3D features (if available)
            features.update(self._extract_3d_features(gray, mask))
        
        # Add clinical features if available
        if patient_data:
            features.update(self._extract_clinical_features(patient_data))
        
        return features
    
    def _preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """Apply preprocessing steps to the image."""
        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(image, (5, 5), 0)
        
        # Apply CLAHE for contrast enhancement
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(blurred)
        
        return enhanced
    
    def _segment_nodule(self, image: np.ndarray) -> np.ndarray:
        """Basic nodule segmentation using adaptive thresholding and watershed."""
        try:
            # Apply adaptive thresholding
            thresh = cv2.adaptiveThreshold(
                image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                cv2.THRESH_BINARY_INV, 11, 2
            )
            
            # Noise removal
            kernel = np.ones((3, 3), np.uint8)
            opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)
            
            # Sure background area
            sure_bg = cv2.dilate(opening, kernel, iterations=3)
            
            # Finding sure foreground area
            dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
            _, sure_fg = cv2.threshold(dist_transform, 0.7 * dist_transform.max(), 255, 0)
            sure_fg = np.uint8(sure_fg)
            
            # Unknown region
            unknown = cv2.subtract(sure_bg, sure_fg)
            
            # Marker labelling
            _, markers = cv2.connectedComponents(sure_fg)
            
            # Add one to all labels so that sure background is not 0, but 1
            markers = markers + 1
            
            # Mark the region of unknown with zero
            markers[unknown == 255] = 0
            
            # Apply watershed
            markers = cv2.watershed(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR), markers)
            
            # Create mask
            mask = np.zeros_like(image, dtype=np.uint8)
            mask[markers == -1] = 255
            
            return mask
            
        except Exception as e:
            print(f"Segmentation error: {e}")
            return None
    
    def _extract_intensity_features(self, image: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
        """Extract intensity-based features."""
        masked_img = image[mask > 0]
        
        if len(masked_img) == 0:
            return {}
            
        features = {
            'intensity_mean': float(np.mean(masked_img)),
            'intensity_std': float(np.std(masked_img)),
            'intensity_skewness': float(skew(masked_img)),
            'intensity_kurtosis': float(kurtosis(masked_img)),
            'intensity_median': float(np.median(masked_img)),
            'intensity_min': float(np.min(masked_img)),
            'intensity_max': float(np.max(masked_img)),
            'intensity_range': float(np.ptp(masked_img)),
            'intensity_entropy': float(entropy(masked_img)),
        }
        
        # Percentiles
        percentiles = np.percentile(masked_img, [10, 25, 50, 75, 90])
        for i, p in enumerate([10, 25, 50, 75, 90]):
            features[f'intensity_p{p}'] = float(percentiles[i])
            
        return features
    
    def _extract_texture_features(self, image: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
        """Extract texture features including GLCM and LBP."""
        features = {}
        
        # GLCM texture features
        distances = [1, 2, 4]
        angles = [0, np.pi/4, np.pi/2, 3*np.pi/4]
        
        # Calculate GLCM
        glcm = greycomatrix(
            image, 
            distances=distances, 
            angles=angles,
            levels=256,
            symmetric=True, 
            normed=True
        )
        
        # Calculate GLCM properties
        properties = ['contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation', 'ASM']
        
        for prop in properties:
            for i, d in enumerate(distances):
                # Average over angles
                val = np.mean(greycoprops(glcm, prop)[i])
                features[f'glcm_{prop}_d{d}'] = float(val)
        
        # LBP texture features
        radius = 3
        n_points = 8 * radius
        lbp = local_binary_pattern(image, n_points, radius, method='uniform')
        
        # Calculate LBP histogram
        hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, n_points + 3), 
                              range=(0, n_points + 2))
        
        # Normalize
        hist = hist.astype(float)
        hist /= (hist.sum() + 1e-7)
        
        # Add LBP features
        for i, val in enumerate(hist):
            features[f'lbp_bin_{i}'] = float(val)
        
        return features
    
    def _extract_shape_features(self, mask: np.ndarray) -> Dict[str, float]:
        """Extract shape-based features from the nodule mask."""
        features = {}
        
        # Label the mask
        label_img = measure.label(mask)
        props = measure.regionprops(label_img)
        
        if not props:
            return features
            
        # Get the largest region
        region = max(props, key=lambda x: x.area)
        
        # Basic shape features
        features.update({
            'area': float(region.area),
            'perimeter': float(region.perimeter),
            'eccentricity': float(region.eccentricity),
            'solidity': float(region.solidity),
            'extent': float(region.extent),
            'convex_area': float(region.convex_area),
            'equivalent_diameter': float(region.equivalent_diameter),
            'major_axis_length': float(region.major_axis_length),
            'minor_axis_length': float(region.minor_axis_length),
            'orientation': float(region.orientation),
        })
        
        # Calculate additional shape features
        if region.perimeter > 0:
            features['circularity'] = float((4 * np.pi * region.area) / (region.perimeter ** 2))
        else:
            features['circularity'] = 0.0
            
        # Calculate sphericity
        if region.area > 0 and region.convex_area > 0:
            features['sphericity'] = float(np.sqrt((4 * np.pi * region.area) / (region.convex_area ** 2)))
        else:
            features['sphericity'] = 0.0
            
        # Calculate elongation
        if region.minor_axis_length > 0:
            features['elongation'] = float(1.0 - (region.minor_axis_length / region.major_axis_length))
        else:
            features['elongation'] = 0.0
            
        return features
    
    def _extract_wavelet_features(self, image: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
        """Extract wavelet transform-based features."""
        features = {}
        
        # Apply wavelet transform
        coeffs = pywt.wavedec2(image, 'db1', level=2)
        
        # Flatten coefficients and calculate statistics
        for i, coeff in enumerate(coeffs):
            if i == 0:  # Approximation coefficients
                coeff_flat = coeff.ravel()
                prefix = 'wavelet_approx_'
            else:  # Detail coefficients
                coeff_flat = np.concatenate([c.ravel() for c in coeff])
                prefix = f'wavelet_detail_{i-1}_'
            
            if len(coeff_flat) > 0:
                features.update({
                    f'{prefix}mean': float(np.mean(coeff_flat)),
                    f'{prefix}std': float(np.std(coeff_flat)),
                    f'{prefix}energy': float(np.sum(coeff_flat ** 2)),
                    f'{prefix}entropy': float(entropy(np.abs(coeff_flat))),
                })
        
        return features
    
    def _extract_edge_features(self, image: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
        """Extract edge and margin-related features."""
        features = {}
        
        # Find edges using Canny
        edges = feature.canny(image, sigma=1.0, low_threshold=0.1, high_threshold=0.2)
        
        # Find contours
        contours, _ = cv2.findContours(
            mask.astype(np.uint8), 
            cv2.RETR_EXTERNAL, 
            cv2.CHAIN_APPROX_SIMPLE
        )
        
        if contours:
            # Get the largest contour
            contour = max(contours, key=cv2.contourArea)
            
            # Calculate contour properties
            contour_area = cv2.contourArea(contour)
            hull = cv2.convexHull(contour)
            hull_area = cv2.contourArea(hull)
            
            # Calculate convexity defects
            if len(contour) > 3:  # Need at least 4 points for convexity defects
                hull_indices = cv2.convexHull(contour, returnPoints=False)
                defects = cv2.convexityDefects(contour, hull_indices)
                
                if defects is not None:
                    # Calculate average depth of convexity defects
                    depths = defects[:, 0, -1] / 256.0
                    features.update({
                        'edge_avg_defect_depth': float(np.mean(depths)) if len(depths) > 0 else 0.0,
                        'edge_max_defect_depth': float(np.max(depths)) if len(depths) > 0 else 0.0,
                        'edge_num_defects': float(len(depths)),
                    })
            
            # Calculate edge sharpness
            edge_pixels = edges & mask.astype(bool)
            edge_sharpness = np.mean(image[edge_pixels]) if np.any(edge_pixels) else 0.0
            
            features.update({
                'edge_density': float(np.mean(edges)),
                'edge_sharpness': float(edge_sharpness),
                'convexity': float(contour_area / hull_area) if hull_area > 0 else 0.0,
            })
        
        return features
    
    def _extract_fractal_features(self, mask: np.ndarray) -> Dict[str, float]:
        """Extract fractal dimension and complexity features."""
        features = {}
        
        def fractal_dimension(Z: np.ndarray) -> float:
            """Calculate fractal dimension of a 2D array."""
            # Only for 2D image
            assert(len(Z.shape) == 2)
            
            # From https://gist.github.com/rougier/numpy-10087
            def boxcount(Z, k):
                S = np.add.reduceat(
                    np.add.reduceat(Z, np.arange(0, Z.shape[0], k), axis=0),
                    np.arange(0, Z.shape[1], k), 
                    axis=1
                )
                return len(np.where((S > 0) & (S < k * k))[0])
            
            # Transform Z into a binary array
            Z = (Z > 0)
            
            # Minimal dimension of image
            p = min(Z.shape)
            
            # Greatest power of 2 less than or equal to p
            n = 2**np.floor(np.log(p)/np.log(2))
            n = int(np.log(n)/np.log(2))
            
            # Extract successive exponent sizes
            sizes = 2**np.arange(n, 1, -1)
            
            # Actual box counting with decreasing size
            counts = []
            for size in sizes:
                counts.append(boxcount(Z, size))
            
            # Fit the log-log data
            if len(counts) > 1 and counts[0] > 0:
                coeffs = np.polyfit(np.log(sizes), np.log(counts), 1)
                return -coeffs[0]
            else:
                return 0.0
        
        # Calculate fractal dimension
        if np.any(mask):
            features['fractal_dimension'] = float(fractal_dimension(mask))
        
        return features
    
    def _extract_3d_features(self, image: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
        """Extract 3D features (placeholder for 3D volume data)."""
        # This is a placeholder for 3D feature extraction
        # In a real implementation, this would process 3D volume data
        return {}
    
    def _extract_clinical_features(self, patient_data: Dict) -> Dict[str, float]:
        """Extract and format clinical features."""
        features = {}
        
        # Standardize clinical features
        if 'age' in patient_data:
            features['patient_age'] = float(patient_data['age'])
            
        if 'sex' in patient_data:
            # Encode sex as binary (0 for female, 1 for male)
            features['patient_sex'] = 1.0 if str(patient_data['sex']).lower() in ['m', 'male'] else 0.0
            
        if 'smoking_status' in patient_data:
            # Encode smoking status (0: never, 1: former, 2: current)
            status = str(patient_data['smoking_status']).lower()
            if 'never' in status:
                features['smoking_status'] = 0.0
            elif 'former' in status:
                features['smoking_status'] = 1.0
            elif 'current' in status:
                features['smoking_status'] = 2.0
                
        if 'tumor_markers' in patient_data and isinstance(patient_data['tumor_markers'], dict):
            # Add tumor markers if available
            markers = patient_data['tumor_markers']
            for marker, value in markers.items():
                try:
                    features[f'tumor_marker_{marker.lower()}'] = float(value)
                except (ValueError, TypeError):
                    continue
                    
        return features
