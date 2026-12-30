"""Retired résumé/Mongo migration entry point.

The portfolio assistant now reads public résumé JSON directly and indexes only
published Field Notes. This compatibility command delegates to the notes-only
indexer, whose default is a no-network dry run.
"""
from scripts.index_notes import main


if __name__ == "__main__":
    print("Legacy Mongo/resume ingestion is retired; this command is notes-only.")
    main()
