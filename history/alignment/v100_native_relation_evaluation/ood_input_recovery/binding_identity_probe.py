"""Read-only identity check within an existing owned GPU allocation.

No simulator GL context, model, teacher, optimizer or rollout is instantiated.
Cross-check the existing EGL_NV_device_cuda selection with persistent UUID/PCI.
"""
import argparse,ctypes,json,os,socket,time
from pathlib import Path


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--out',required=True);args=parser.parse_args()
    assert os.environ.get('SLURM_JOB_ID')
    out=Path(args.out);out.mkdir(parents=True,exist_ok=False)
    started=time.monotonic()
    from bind_egl_cuda import bind_egl_to_current_cuda
    binding=bind_egl_to_current_cuda(out/'binding')
    from robosuite.renderers.context import egl_context
    assert egl_context.EGL_DISPLAY is None
    egl=egl_context.EGL;driver=ctypes.CDLL('libcuda.so.1')
    handle=ctypes.c_int();assert driver.cuCtxGetDevice(ctypes.byref(handle))==0
    pci=ctypes.create_string_buffer(64)
    assert driver.cuDeviceGetPCIBusId(pci,64,handle)==0
    uuid=(ctypes.c_ubyte*16)()
    uuid_function=getattr(driver,'cuDeviceGetUuid_v2',driver.cuDeviceGetUuid)
    assert uuid_function(ctypes.byref(uuid),handle)==0
    cuda_uuid=bytes(uuid).hex()
    pointer=egl.eglGetProcAddress('eglQueryDeviceBinaryEXT')
    binary=(ctypes.CFUNCTYPE(egl.EGLBoolean,egl.EGLDeviceEXT,egl.EGLint,egl.EGLint,ctypes.c_void_p,ctypes.POINTER(egl.EGLint))(pointer) if pointer else None)
    pointer=egl.eglGetProcAddress('eglQueryDeviceStringEXT');assert pointer
    string=ctypes.CFUNCTYPE(ctypes.c_char_p,egl.EGLDeviceEXT,egl.EGLint)(pointer)
    rows=[]
    for index,device in enumerate(egl.eglQueryDevicesEXT()):
        row={'EGL_index':index}
        ext=string(device,0x3055)
        row['extensions']=ext.decode() if ext else None
        for name,token in [('render_node',0x3377),('DRM_device',0x3233)]:
            value=string(device,token);row[name]=value.decode() if value else None
            if not value:egl.eglGetError()
            if value:
                link=Path('/sys/class/drm')/Path(value.decode()).name/'device'
                row[name+'_PCI']=link.resolve().name if link.exists() else None
        if binary and 'EGL_EXT_device_persistent_id' in (row['extensions'] or ''):
            value=(ctypes.c_ubyte*16)();size=egl.EGLint()
            success=bool(binary(device,0x335C,16,ctypes.byref(value),ctypes.byref(size)))
            row['UUID']=bytes(value).hex() if success and size.value==16 else None
            if not success:egl.eglGetError()
        else:row['UUID']=None
        row['UUID_matches_current_CUDA']=row['UUID']==cuda_uuid if row['UUID'] else None
        rows.append(row)
    selected=rows[binding['selected_EGL_index']]
    report={'status':'completed_read_only_identity_probe','job_id':os.environ['SLURM_JOB_ID'],
        'step_id':os.environ.get('SLURM_STEP_ID'),'hostname':socket.gethostname(),
        'binding':binding,'current_CUDA_PCI':pci.value.decode(),'current_CUDA_UUID':cuda_uuid,
        'devices':rows,'selected_UUID_matches_current_CUDA':selected['UUID_matches_current_CUDA'],
        'seconds':time.monotonic()-started,'optimizer_updates':0,'policy_actions':0,
        'no_GL_context':egl_context.EGL_DISPLAY is None,
        'source_refs':['https://registry.khronos.org/EGL/extensions/NV/EGL_NV_device_cuda.txt',
                       'https://registry.khronos.org/EGL/extensions/EXT/EGL_EXT_device_persistent_id.txt',
                       'https://registry.khronos.org/EGL/extensions/EXT/EGL_EXT_device_drm_render_node.txt']}
    (out/'completed.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)
    assert report['selected_UUID_matches_current_CUDA'] is not False,'Independent physical identity mismatch'

if __name__=='__main__':main()
