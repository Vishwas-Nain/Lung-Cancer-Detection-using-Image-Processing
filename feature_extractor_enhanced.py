"""
Enhanced Feature Extraction Module for Lung Nodule Analysis
Implements comprehensive radiomic and semantic feature extraction.
"""

import numpy as np
import cv2
import pywt
import pandas as pd
from typing import Dict, List, Tuple, Optional, Union, Any
from scipy import ndimage as ndi
from scipy.stats import skew, kurtosis, entropy, gaussian_kde
from scipy.spatial import ConvexHull
from skimage import (
    feature, measure, filters, exposure, morphology,
    segmentation, transform, util
)
from skimage.feature import greycomatrix, greycoprops, local_binary_pattern
from skimage.filters import gabor
from skimage.measure import regionprops, regionprops_table

class EnhancedLungNoduleFeatureExtractor:
    """Extracts comprehensive radiomic and semantic features from lung nodule images."""
    
    def __init__(self):
        self.feature_names = []
        self._initialize_feature_functions()
    
    def _initialize_feature_groups(self):
        """Initialize feature extraction functions for different feature groups."""
        self.feature_groups = {
            'morphology': self._extract_morphology_features,
            'intensity': self._extract_intensity_features,
            'texture': self._extract_texture_features,
            'wavelet': self._extract_wavelet_features,
            'gradient': self._extract_gradient_features,
            'fractal': self._extract_fractal_features,
            'shape': self._extract_shape_features,
            'margin': self._extract_margin_features,
            'clinical': self._extract_clinical_features
        }
    
    def extract_all_features(self, image: np.ndarray, 
                           mask: Optional[np.ndarray] = None,
                           patient_data: Optional[Dict] = None) -> Dict[str, float]:
        """Extract comprehensive set of features from lung nodule image."""
        try:
            # Convert to grayscale if needed
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            else:
                gray = image.astype(np.float32)
            
            # Normalize and preprocess
            gray = self._normalize_image(gray)
            processed = self._preprocess_image(gray)
            
            # Segment nodule if no mask provided
            if mask is None:
                mask = self._segment_nodule(processed)
            
            features = {}
            if mask is not None and np.any(mask):
                # Extract features from all groups
                for group_name, extractor in self.feature_groups.items():
                    if group_name == 'clinical':
                        if patient_data:
                            features.update(extractor(patient_data))
                    else:
                        features.update(extractor(processed, mask))
            
            return features
            
        except Exception as e:
            print(f"Feature extraction error: {str(e)}")
            return {}
    
    def _normalize_image(self, image: np.ndarray) -> np.ndarray:
        """Normalize image intensity values."""
        return cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    
    def _preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """Apply preprocessing steps to enhance image quality."""
        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(image, (5, 5), 0)
        
        # Apply CLAHE for contrast enhancement
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(blurred)
        
        return enhanced
    
    def _segment_nodule(self, image: np.ndarray) -> np.ndarray:
        """Segment nodule using adaptive thresholding and watershed."""
        try:
            # Apply adaptive thresholding
            thresh = cv2.adaptiveThreshold(
                image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                cv2.THRESH_BINARY_INV, 11, 2
            )
            
            # Noise removal and morphological operations
            kernel = np.ones((3, 3), np.uint8)
            opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)
            
            # Sure background area
            sure_bg = cv2.dilate(opening, kernel, iterations=3)
            
            # Sure foreground area
            dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
            _, sure_fg = cv2.threshold(dist_transform, 0.7 * dist_transform.max(), 255, 0)
            sure_fg = np.uint8(sure_fg)
            
            # Unknown region
            unknown = cv2.subtract(sure_bg, sure_fg)
            
            # Marker labelling and watershed
            _, markers = cv2.connectedComponents(sure_fg)
            markers = markers + 1
            markers[unknown == 255] = 0
            
            markers = cv2.watershed(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR), markers)
            mask = np.zeros_like(image, dtype=np.uint8)
            mask[markers == -1] = 255
            
            return mask
            
        except Exception as e:
            print(f"Segmentation error: {e}")
            return None
    
    def _extract_morphology_features(self, image: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
        """Extract morphological features including size, shape, and margin characteristics."""
        features = {}
        
        # Get region properties
        label_img = measure.label(mask)
        props = measure.regionprops(label_img, intensity_image=image)
        
        if not props:
            return features
            
        region = max(props, key=lambda x: x.area)
        
        # Basic size features
        features.update({
            'size_max_diameter': float(region.major_axis_length),
            'size_min_diameter': float(region.minor_axis_length),
            'size_equivalent_diameter': float(region.equivalent_diameter),
            'size_area': float(region.area),
            'size_perimeter': float(region.perimeter),
            'size_compactness': float((region.perimeter ** 2) / (4 * np.pi * region.area) if region.area > 0 else 0),
        })
        
        # Shape features
        features.update({
            'shape_eccentricity': float(region.eccentricity),
            'shape_solidity': float(region.solidity),
            'shape_extent': float(region.extent),
            'shape_convex_area': float(region.convex_area),
            'shape_orientation': float(region.orientation),
            'shape_sphericity': float(np.sqrt((4 * np.pi * region.area) / (region.perimeter ** 2)) 
                                   if region.perimeter > 0 else 0),
            'shape_roundness': float((4 * region.area) / (np.pi * (region.major_axis_length ** 2))),
        })
        
        return features
    
    def _extract_intensity_features(self, image: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
        """Extract intensity-based statistical features."""
        masked_img = image[mask > 0]
        
        if len(masked_img) == 0:
            return {}
            
        # Basic statistics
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
        """Extract texture features including GLCM, LBP, and Gabor features."""
        features = {}
        
        # GLCM features with multiple distances and angles
        distances = [1, 2, 4, 8]
        angles = [0, np.pi/4, np.pi/2, 3*np.pi/4]
        
        glcm = greycomatrix(
            image, 
            distances=distances,
            angles=angles,
            levels=256,
            symmetric=True,
            normed=True
        )
        
        # Extended GLCM properties
        properties = [
            'contrast', 'dissimilarity', 'homogeneity', 'energy',
            'correlation', 'ASM', 'homogeneity_2', 'max_probability'
        ]
        
        for prop in properties:
            for d in distances:
                val = np.mean(greycoprops(glcm, prop))
                features[f'glcm_{prop}_d{d}'] = float(val)
        
        # Multi-scale LBP features
        for radius in [1, 2, 3]:
            n_points = 8 * radius
            for method in ['default', 'uniform', 'var']:
                lbp = local_binary_pattern(
                    image, 
                    n_points, 
                    radius, 
                    method=method
                )
                
                hist, _ = np.histogram(
                    lbp.ravel(), 
                    bins=n_points + 2,
                    range=(0, n_points + 2)
                )
                
                hist = hist.astype(float)
                hist /= (hist.sum() + 1e-7)
                
                for i, val in enumerate(hist):
                    features[f'lbp_r{radius}_{method}_bin{i}'] = float(val)
                
                features.update({
                    f'lbp_r{radius}_{method}_mean': float(np.mean(lbp)),
                    f'lbp_r{radius}_{method}_std': float(np.std(lbp)),
                    f'lbp_r{radius}_{method}_entropy': float(entropy(hist + 1e-10)),
                })
        
        return features
    
    def _extract_wavelet_features(self, image: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
        """Extract multi-scale wavelet transform features."""
        features = {}
        
        # Define wavelet types to use
        wavelet_types = ['db1', 'db2', 'sym4']
        
        for wavelet in wavelet_types:
            try:
                # Apply 2D wavelet transform (2 levels)
                coeffs = pywt.wavedec2(image, wavelet, level=2)
                
                # Process each level and direction
                for i, coeff in enumerate(coeffs):
                    if i == 0:  # Approximation coefficients (LL)
                        coeff_flat = coeff.ravel()
                        prefix = f'wavelet_{wavelet}_approx_'
                    else:  # Detail coefficients (LH, HL, HH)
                        coeff_flat = np.concatenate([c.ravel() for c in coeff])
                        directions = ['LH', 'HL', 'HH']
                        for j, c in enumerate(coeff):
                            c_flat = c.ravel()
                            if len(c_flat) > 0:
                                dir_prefix = f'wavelet_{wavelet}_detail_L{i-1}_{directions[j]}_'
                                features.update({
                                    f'{dir_prefix}mean': float(np.mean(c_flat)),
                                    f'{dir_prefix}std': float(np.std(c_flat)),
                                    f'{dir_prefix}energy': float(np.sum(c_flat ** 2)),
                                    f'{dir_prefix}entropy': float(entropy(np.abs(c_flat) + 1e-10)),
                                })
                    
                    # Only process approximation coefficients for higher levels
                    if len(coeff_flat) > 0:
                        features.update({
                            f'{prefix}mean': float(np.mean(coeff_flat)),
                            f'{prefix}std': float(np.std(coeff_flat)),
                            f'{prefix}energy': float(np.sum(coeff_flat ** 2)),
                            f'{prefix}entropy': float(entropy(np.abs(coeff_flat) + 1e-10)),
                        })
                
            except Exception as e:
                print(f"Error with {wavelet} wavelet: {e}")
                continue
        
        return features
    
    def _extract_gradient_features(self, image: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
        """Extract gradient-based features."""
        features = {}
        
        # Calculate gradients
        grad_x = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)
        
        # Calculate gradient magnitude and orientation
        grad_mag = np.sqrt(grad_x**2 + grad_y**2)
        grad_orient = np.arctan2(grad_y, grad_x) * (180 / np.pi)  # Convert to degrees
        
        # Mask gradients
        grad_mag_masked = grad_mag[mask > 0]
        grad_orient_masked = grad_orient[mask > 0]
        
        if len(grad_mag_masked) > 0:
            features.update({
                'gradient_magnitude_mean': float(np.mean(grad_mag_masked)),
                'gradient_magnitude_std': float(np.std(grad_mag_masked)),
                'gradient_orientation_mean': float(np.mean(grad_orient_masked)),
                'gradient_orientation_std': float(np.std(grad_orient_masked)),
            })
        
        return features
    
    def _extract_fractal_features(self, mask: np.ndarray) -> Dict[str, float]:
        """Extract fractal dimension and complexity features."""
        features = {}
        
        def box_count(Z, k):
            """Helper function for box counting."""
            S = np.add.reduceat(
                np.add.reduceat(Z, np.arange(0, Z.shape[0], k), axis=0),
                np.arange(0, Z.shape[1], k), 
                axis=1
            )
            return len(np.where((S > 0) & (S < k * k))[0])
        
        def fractal_dimension(Z):
            """Calculate fractal dimension using box counting method."""
            # Only for 2D image
            if len(Z.shape) != 2:
                return 0.0
                
            # Transform Z into a binary array
            Z = (Z > 0)
            
            # Minimal dimension of image
            p = min(Z.shape)
            
            # Greatest power of 2 less than or equal to p
            n = 2**np.floor(np.log(p)/np.log(2))
            n = int(np.log(n)/np.log(2)) if n > 0 else 1
            
            # Extract successive exponent sizes
            sizes = 2**np.arange(n, 1, -1)
            
            # Actual box counting with decreasing size
            counts = []
            for size in sizes:
                counts.append(box_count(Z, int(size)))
            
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
    
    def _extract_shape_features(self, image: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
        """Extract advanced shape features."""
        features = {}
        
        # Find contours
        contours, _ = cv2.findContours(
            mask.astype(np.uint8),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )
        
        if not contours:
            return features
            
        # Get the largest contour
        contour = max(contours, key=cv2.contourArea)
        
        # Calculate convex hull
        hull = cv2.convexHull(contour)
        
        # Calculate solidity (area / convex area)
        area = cv2.contourArea(contour)
        hull_area = cv2.contourArea(hull)
        solidity = float(area) / hull_area if hull_area > 0 else 0.0
        
        # Calculate extent (area / bounding rectangle area)
        _, _, w, h = cv2.boundingRect(contour)
        rect_area = w * h
        extent = float(area) / rect_area if rect_area > 0 else 0.0
        
        # Calculate aspect ratio
        aspect_ratio = float(w) / h if h > 0 else 0.0
        
        features.update({
            'shape_convexity': solidity,
            'shape_extent': extent,
            'shape_aspect_ratio': aspect_ratio,
            'shape_perimeter': float(cv2.arcLength(contour, True)),
            'shape_equi_diameter': float(np.sqrt(4 * area / np.pi)) if area > 0 else 0.0,
        })
        
        return features
    
    def _extract_margin_features(self, image: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
        """Extract margin-related features including spiculation and lobulation."""
        features = {}
        
        # Find contours
        contours, _ = cv2.findContours(
            mask.astype(np.uint8),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )
        
        if not contours:
            return features
            
        # Get the largest contour
        contour = max(contours, key=cv2.contourArea)
        
        # Calculate convex hull and convexity defects
        hull = cv2.convexHull(contour, returnPoints=False)
        defects = cv2.convexityDefects(contour, hull) if len(hull) > 2 else None
        
        if defects is not None:
            # Calculate statistics of convexity defects
            depths = defects[:, 0, 3] / 256.0  # Normalize depth
            
            features.update({
                'margin_defect_count': float(len(defects)),
                'margin_avg_defect_depth': float(np.mean(depths)) if len(depths) > 0 else 0.0,
                'margin_max_defect_depth': float(np.max(depths)) if len(depths) > 0 else 0.0,
                'margin_std_defect_depth': float(np.std(depths)) if len(depths) > 1 else 0.0,
            })
            
            # Calculate spiculation index
            perimeter = cv2.arcLength(contour, True)
            spiculation = len(defects) / perimeter if perimeter > 0 else 0.0
            features['margin_spiculation_index'] = float(spiculation)
        
        # Calculate margin gradient
        edges = cv2.Canny(image, 100, 200)
        margin_gradient = np.mean(edges[mask > 0]) if np.any(mask) else 0.0
        features['margin_gradient'] = float(margin_gradient)
        
        return features
    
    def _extract_clinical_features(self, patient_data: Dict) -> Dict[str, float]:
        """Extract and format clinical features."""
        features = {}
        
        if not patient_data:
            return features
        
        # Age
        if 'age' in patient_data:
            try:
                features['clinical_age'] = float(patient_data['age'])
            except (ValueError, TypeError):
                pass
        
        # Sex (0: female, 1: male)
        if 'sex' in patient_data:
            sex = str(patient_data['sex']).lower()
            if 'm' in sex or 'male' in sex:
                features['clinical_sex'] = 1.0
            elif 'f' in sex or 'female' in sex:
                features['clinical_sex'] = 0.0
        
        # Smoking status (0: never, 1: former, 2: current)
        if 'smoking_status' in patient_data:
            status = str(patient_data['smoking_status']).lower()
            if 'never' in status:
                features['clinical_smoking_status'] = 0.0
            elif 'former' in status:
                features['clinical_smoking_status'] = 1.0
            elif 'current' in status:
                features['clinical_smoking_status'] = 2.0
        
        # Pack-years of smoking
        if 'pack_years' in patient_data:
            try:
                features['clinical_pack_years'] = float(patient_data['pack_years'])
            except (ValueError, TypeError):
                pass
        
        # Family history of cancer
        if 'family_history' in patient_data:
            features['clinical_family_history'] = 1.0 if patient_data['family_history'] else 0.0
        
        # Previous cancer history
        if 'cancer_history' in patient_data:
            features['clinical_cancer_history'] = 1.0 if patient_data['cancer_history'] else 0.0
        
        # Tumor markers
        if 'tumor_markers' in patient_data and isinstance(patient_data['tumor_markers'], dict):
            markers = patient_data['tumor_markers']
            for marker, value in markers.items():
                try:
                    features[f'clinical_tumor_marker_{marker.lower()}'] = float(value)
                except (ValueError, TypeError):
                    continue
        
        return features
