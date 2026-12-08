"""Unified future runner. Imports sklearn only at execution, never per representation implementation."""
from __future__ import annotations
import importlib.util

def sklearn_available():return importlib.util.find_spec('sklearn') is not None

def backend_requirement_message():
 return 'scikit-learn is required for the frozen LinearSVC, RandomForestClassifier, StandardScaler, PCA and GroupKFold protocol but is unavailable in this environment.'
