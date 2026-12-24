Your overal task is to completely build/train/test/verify the text assembler as described by parakeet-assembler-design.md

It must be implemented as a standalone Python package, with an interface that makes it easy to swap out the current ASR assembler component in the ~/git/apartmentlines/prisma-voice-bot project.

Your very first need is high quality training data. I've loaded over 8,000 voicemail audio files to /media/hunmonk/storage/model-fine-tunes/ assembler-training-data, and we will certainly need these two very important pieces of additional metadata for the training/test set:

1. Complete accurate transcriptions of each audio file. You'll download, configure, and run https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2 to perform batch transcription on all of these audio files. There is currently about 7GB VRAM free on the local NVIDIA 3090 GPU, if you need more VRAM than that to accomplish this task, then let me know and I'll free it up.
2. Text only partials/final for these same audio files. This will be accomplished using the available Docker/WS bridge setup locally, using the asr-nim-parakeet-ctc-0_6b-asr model. If it's not possible to use that existing Docker setup to get the required partials/final for our train/test set, let me know and we can figure out how to set up that parakeet model to get this data.

Consider carefully how you'll store this valuable metadata, such that it makes preparation and usage of the test/train set easy.

Once you have the test/train set prepared using the data gathering methods above, proceed to the full implementation of the assembler architecture and final Python convenience package, per parakeet-assembler-design.md Use $python-coding for all Python code. Use AI/machine learning best practices to architect the assembler, test it, validate it, and prepare it for release usage.

If you need any informaiton from me along the way, ask. Otherwise, just complete the goal.
