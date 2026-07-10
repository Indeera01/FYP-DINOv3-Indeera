python explainability_toolkit.py \
 --model-path temporal_cnn_dino_125.pth \
 --embeddings logits-output/.temp/embeddings/my_video.npy \
 --frame-dir logits-output/.temp/preprocessed_frames/my_video \
 --method both --top-k 5 --output-dir explanations
