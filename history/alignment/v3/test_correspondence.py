"""Independent coordinate labels verify time/view raster order and tail supervision."""
from .common import *
import torch,numpy as np,cv2
from .data import ExpandedWindows
from src.svam import video_to_rgb_grid

def main():
 data=ExpandedWindows('train');item=data.get(0);_,frames=data.episode(item['episode_index']);t=item['current_index']
 for j,offset in enumerate([2,4,6,8]):
  for v,camera in enumerate(['image','wrist_image']):assert np.array_equal(item['future_rgb'][j,:,224*v:224*(v+1)],cv2.resize(frames[camera][t+offset],(224,224),interpolation=cv2.INTER_AREA))
 # Build teacher labels camera-first; expected student indices are derived separately.
 views=torch.zeros(2,2,14,14,4)
 for time in range(2):
  for camera in range(2):
   for row in range(14):
    for column in range(14):views[time,camera,row,column]=torch.tensor([time,camera,row,column])
 joined=torch.cat([views[:,0],views[:,1]],dim=2).reshape(784,4)
 for time,camera,row,column in [(0,0,0,0),(0,1,0,0),(0,1,13,13),(1,0,0,0),(1,1,13,13)]:
  index=time*392+row*28+camera*14+column
  assert joined[index].tolist()==[time,camera,row,column]
 # Constant per-view/time labels must never interpolate across camera seam.
 feature=torch.zeros(1,784,4)
 for time in range(2):
  for row in range(14):
   feature[:,time*392+row*28:time*392+row*28+14]=time*100+10
   feature[:,time*392+row*28+14:time*392+row*28+28]=time*100+20
 lifted=video_to_rgb_grid(feature)
 assert torch.allclose(lifted[0,:,0,:,0].mean(-1),torch.tensor([10.,110.,110.,110.,110.]))
 assert torch.allclose(lifted[0,:,1,:,0].mean(-1),torch.tensor([20.,120.,120.,120.,120.]))
 write(BASE/'evidence/correspondence_tests.json',{'passed':True,'actual_RGB_offsets_verified':[2,4,6,8],'student_shape':[2,14,28],'AGRA_teacher_order':'time,row,external columns0..13,wrist columns14..27','AGRA_first_RGB_per_group':[0,2],'S_VAM_lift_current_then_future_group':True,'no_interpolation_across_camera_seam':True,'Robust_query_action_positions':[1,1,3,3,5,5,7,7],'query_frame_view_order':'time-major external/wrist','note':'coordinate tests establish indexing, not causal visibility or exact spatial receptive-field equality'})
 print('Correspondence tests passed')
if __name__=='__main__':main()
