"""Map EGL to the actual current CUDA device using EGL_NV_device_cuda.

CUDA's local Slurm ordinal is not an EGL device index. Keep CUDA_VISIBLE_DEVICES
unchanged. Query compatible CUdevice handles instead of assuming either ordinal.
"""
import ctypes
import json
import os
from pathlib import Path


def bind_egl_to_current_cuda(out):
    assert os.environ.get('SLURM_JOB_ID'),'GPU binding must run in an allocation'
    import torch
    original=os.environ.get('CUDA_VISIBLE_DEVICES')
    assert torch.cuda.device_count()==1,'This project requests one GPU per job'
    anchor=torch.empty(1,device='cuda')
    driver=ctypes.CDLL('libcuda.so.1');device=ctypes.c_int()
    assert driver.cuCtxGetDevice(ctypes.byref(device))==0
    # Import the existing package before setting the EGL-specific ordinal: its
    # import-time guard incorrectly compares EGL indices with local CUDA IDs.
    # No GL context has been created, and CUDA visibility is never changed.
    from simulator_logging import prepare_simulator_logging
    prepare_simulator_logging(out)
    from robosuite.renderers.context import egl_context
    assert egl_context.EGL_DISPLAY is None,'Binding must precede any GL context'
    egl=egl_context.EGL
    pointer=egl.eglGetProcAddress('eglQueryDeviceAttribEXT');assert pointer
    query=ctypes.CFUNCTYPE(egl.EGLBoolean,egl.EGLDeviceEXT,egl.EGLint,ctypes.POINTER(ctypes.c_ssize_t))(pointer)
    mapping=[]
    for index,item in enumerate(egl.eglQueryDevicesEXT()):
        value=ctypes.c_ssize_t(-1)
        success=bool(query(item,0x323A,ctypes.byref(value)))  # EGL_CUDA_DEVICE_NV
        mapping.append({'EGL_index':index,'CUDA_driver_device_handle':value.value if success else None})
        if not success:egl.eglGetError()
    matches=[r['EGL_index'] for r in mapping if r['CUDA_driver_device_handle']==device.value]
    assert len(matches)==1,{'current_CUdevice':device.value,'EGL_mapping':mapping}
    selected=matches[0];os.environ['MUJOCO_EGL_DEVICE_ID']=str(selected)
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==original
    report={'CUDA_VISIBLE_DEVICES_unchanged':original,'SLURM_JOB_GPUS':os.environ.get('SLURM_JOB_GPUS'),
            'current_CUDA_driver_device_handle':device.value,'selected_EGL_index':selected,'EGL_mapping':mapping,
            'CUDA_name':torch.cuda.get_device_name(0),'source':'https://registry.khronos.org/EGL/extensions/NV/EGL_NV_device_cuda.txt',
            'no_model_or_case_change':True,'installed_packages_unchanged':True}
    path=Path(out);path.mkdir(parents=True,exist_ok=True);(path/'EGL_CUDA_binding.json').write_text(json.dumps(report,indent=2)+'\n')
    del anchor
    return report
