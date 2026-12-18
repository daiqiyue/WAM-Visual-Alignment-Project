"""Process unique actual frames, then reconstruct identical four-frame clips.

No interpolation in time or image augmentation. The official processor still
handles resize/crop/normalization. No model encoder or training step is called.
"""
import torch


def reconstruct_unique(processor,frames,endpoints,timeline,length):
    indices=[timeline.causal_clip(end,length) for end in endpoints]
    unique=sorted({i for group in indices for i in group})
    lookup={frame:i for i,frame in enumerate(unique)}
    videos=[frames[camera][unique] for camera in ['image','wrist_image']]
    value=processor(videos=videos,return_tensors='pt')['pixel_values_videos']
    assert value.shape==(2,len(unique),3,256,256),value.shape
    clips=[value[camera,[lookup[i] for i in group]] for group in indices for camera in range(2)]
    return torch.stack(clips).contiguous(),dict(original_frame_occurrences=len(endpoints)*2*4,
        actual_unique_frames=len(unique)*2,unique_indices=unique,causal_clip_indices=[list(g) for g in indices])
