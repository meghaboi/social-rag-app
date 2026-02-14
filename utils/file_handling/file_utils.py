import os
import logging
import tempfile
from typing import Optional

def _safe_filename(filename: str) -> str:
    """Basic filename sanitizer."""
    return os.path.basename(filename).replace("..", "").strip()

def save_uploaded_file(uploaded_file, destination_dir: Optional[str] = None):
    """Save uploaded file and return the path.

    If destination_dir is provided, save there with a unique filename.
    Otherwise, use a temporary file.
    """
    try:
        filename = _safe_filename(uploaded_file.name)
        file_suffix = os.path.splitext(filename)[1] if '.' in filename else '.txt'

        if destination_dir:
            os.makedirs(destination_dir, exist_ok=True)
            base_name, ext = os.path.splitext(filename)
            candidate = os.path.join(destination_dir, filename)
            counter = 1
            while os.path.exists(candidate):
                candidate = os.path.join(destination_dir, f"{base_name}-{counter}{ext}")
                counter += 1
            with open(candidate, "wb") as f:
                f.write(uploaded_file.getvalue())
            logging.info(f"Saved uploaded file '{filename}' to: {candidate}")
            return candidate

        with tempfile.NamedTemporaryFile(delete=False, suffix=file_suffix) as temp:
            temp.write(uploaded_file.getvalue())
            temp_path = temp.name
            logging.info(f"Saved uploaded file '{filename}' to temporary path: {temp_path}")
            return temp_path
    except Exception as e:
        logging.error(f"Error saving uploaded file: {e}")
        return None
