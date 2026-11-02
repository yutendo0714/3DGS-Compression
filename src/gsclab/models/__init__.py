"""COSA-GS variants implemented by subclassing (the COSA-GS submodule is never edited).

Each module here is a drop-in replacement for a COSA training entry point and takes the
same arguments, so it runs through `gsclab.launch --module gsclab.models.<name>`:

    gsclab.models.cosa_int   ← scaffold_codec_int.train (official int codec + switches)

New behaviour is behind config fields whose defaults reproduce the official code.
"""
