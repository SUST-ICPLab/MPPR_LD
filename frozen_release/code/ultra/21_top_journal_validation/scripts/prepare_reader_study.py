"""Compatibility entry point for corrected reader-study preparation.

Version 1 exposed class labels through R/S IDs and original image paths.
Use the version 2 protocol; --root is now required. Existing study packages
must be recreated in a new directory, with only reader/ sent to reviewers.
"""
from prepare_reader_study_v2 import main

if __name__ == "__main__":
    main()
