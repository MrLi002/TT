import numpy as np
import pytest
import torch
from pathlib import Path
from tt.data.events import EventStream, load_events
from tt.data.representations import (make_bin_times, voxel_grid, voxel_context,
                                      build_representation, interpolate_sequence, to_voxel_grid)
from tt.data.tracks import TrackDataset
from tt.config import load_config
from tt.losses import track_loss


def stream(x=(2.,), y=(3.,), t=(.5,), p=(1.,)):
    return EventStream(np.asarray(x, np.float64), np.asarray(y, np.float64), np.asarray(t, np.float64), np.asarray(p, np.float32))


@pytest.mark.parametrize('bins', [2, 5, 16, 128])
def test_time_splat_and_mass_conservation(bins):
    e = stream(x=(2.25, 3.5, 4.), y=(3.5, 4.25, 5.), t=(0., .37, 1.), p=(1., 1., 1.))
    v = to_voxel_grid(e, bins, start_time=0., end_time=1., height=8, width=8)
    assert v.shape == (bins, 8, 8)
    torch.testing.assert_close(v.sum(), torch.tensor(3.))
    assert torch.isfinite(v).all()


def test_one_event_splits_between_neighboring_temporal_bins():
    v = voxel_grid(stream(t=(.25,)), 0, 1, 3, 8, 8)
    assert v[0, 3, 2] == .5 and v[1, 3, 2] == .5
    assert v.sum() == 1


def test_explicit_frame_bounds_do_not_stretch_to_first_last_event():
    v = voxel_grid(stream(t=(.5,)), 0, 1, 5, 8, 8)
    assert v[2, 3, 2] == 1 and v.sum() == 1


def test_context_is_fixed_voxel_neighbor_packaging():
    v = torch.arange(5*3*4).reshape(5, 3, 4).float()
    torch.testing.assert_close(voxel_context(v,1)[0,:,0],v)
    context = voxel_context(v, 4)
    torch.testing.assert_close(context[0, :, 2], v)
    assert context[0, 0, :2].sum() == 0
    torch.testing.assert_close(context[0, 1, 3], v[2])


def test_empty_interval_still_has_exact_bin_count():
    times = make_bin_times(0, .01, 128)
    seq, stats = build_representation(EventStream.empty(), times, 8, 8, {'bins':128,'channels':3})
    assert seq.shape == (1,128,3,8,8) and seq.sum() == 0
    assert stats['node_spacing_s'] == pytest.approx(.01/127)


def test_reverse_raw_events_matches_signed_voxel_reverse():
    e = stream(x=(2.25,4.,5.),y=(3.5,4.,2.),t=(2.,2.37,3.),p=(1.,-1.,1.))
    v=voxel_grid(e,2,3,16,8,8)
    rev=voxel_grid(e.reverse(2,3),2,3,16,8,8)
    torch.testing.assert_close(rev,-v.flip(0),atol=1e-6,rtol=1e-6)


def test_timelens_saved_aliases_and_precision(tmp_path):
    path=tmp_path/'events.npz'
    np.savez(path,x=np.array([[1.123456789]]),y=[[2.]],timestamp=[[.25]],polarity=[[False]])
    ev=load_events(path,time_unit='s',polarity='zero_one')
    assert ev.x[0]==1.123456789 and ev.p[0]==-1 and ev.t[0]==.25
    assert ev.x.dtype==np.float64


def test_remapping_and_partial_boundary_weight():
    y,x=np.mgrid[:8,:8]
    maps=np.stack((x,y)).astype(np.float64)
    maps[0,3,2]=-.25
    v=voxel_grid(stream(),0,1,5,8,8,remapping_maps=maps)
    assert v[2,3,0]==.75 and v.sum()==.75


@pytest.mark.parametrize('bad',[0,1,-1,3.2,True])
def test_invalid_tracking_bin_count_rejected(bad):
    with pytest.raises(ValueError): make_bin_times(0,1,bad)


def test_old_time_or_count_frontend_rejected():
    with pytest.raises(ValueError,match='voxel_bins'):
        build_representation(stream(),make_bin_times(0,1,5),8,8,{'bins':5,'event_representation':'mixed_density_stack'})


def test_physical_time_sampling_and_gradient():
    values=torch.tensor([[[[0.,0.]],[[1.,2.]],[[2.,4.]]]],requires_grad=True)
    sampled=interpolate_sequence(values,[0,.5,1],[.25,.75])
    torch.testing.assert_close(sampled,torch.tensor([[[[.5,1.]],[[1.5,3.]]]]))
    sampled.sum().backward()
    assert values.grad.abs().sum()>0


def test_sparse_gt_loss_uses_physical_times_not_bin_indices():
    pred=torch.tensor([[[[0.,0.]],[[1.,0.]],[[2.,0.]],[[3.,0.]],[[4.,0.]]]],requires_grad=True)
    output={'windows':[{'start':0,'coords':[pred],'visibility':[torch.ones(1,5,1)*.8],'update_mask':torch.ones(1,5,1)}]}
    gt=torch.tensor([[[[1.,0.]],[[3.,0.]]]])
    pos,_=track_loss(output,gt,torch.ones(1,2,1),prediction_times=[0,.25,.5,.75,1],gt_times=[.25,.75])
    assert pos==0
    pos.backward()
    assert pred.grad is not None


def test_bins_cli_override_config():
    cfg=load_config(Path(__file__).resolve().parents[1]/'configs/v2.yaml',bins=64)
    assert cfg['tracker']['bins']==64 and cfg['tracker']['channels']==10


def test_split_owns_boundary_event_once():
    e=stream(x=(2,2,2),y=(3,3,3),t=(0,.5,1),p=(1,1,1))
    left,right=e.split_at(.5)
    assert len(left)==1 and len(right)==2
    vl=voxel_grid(left,0,.5,5,8,8)
    vr=voxel_grid(right,.5,1,5,8,8)
    assert vl.sum()+vr.sum()==3


@pytest.mark.parametrize('bins',[1,2,5,16,32,128])
def test_matches_actual_timelens_upstream_golden(bins):
    with np.load(Path(__file__).parent/'fixtures/timelens_voxel_golden.npz') as f:
        features=f['features']
        e=EventStream(features[:,0],features[:,1],features[:,2],features[:,3].astype(np.float32))
        v=voxel_grid(e,float(f['start']),float(f['end']),bins,int(f['height']),int(f['width']))
        torch.testing.assert_close(v,torch.from_numpy(f[f'voxel_{bins}']),atol=5e-6,rtol=5e-6)


@pytest.mark.parametrize('bins',[2,17,128])
def test_pipeline_really_uses_requested_bin_count(smoke_cfg,bins):
    from tt.models.timetracker import TimeTracker
    smoke_cfg['tracker']['bins']=bins
    model=TimeTracker(smoke_cfg).eval()
    image=torch.rand(1,3,64,64)
    with torch.no_grad():
        out,state=model(image,image,stream(x=(20,),y=(20,),t=(.005,)),0,.02,[.01])
    assert len(state.times)==bins
    assert state.stats['forward']['bins']==bins
    assert torch.isfinite(out[0]['pred']).all()


def test_track_dataset_keeps_annotation_axis_and_prediction_axis_separate(tmp_path,smoke_cfg):
    import json
    image=np.zeros((64,64,3),np.float32)
    gt_times=np.array([0.,.01,.02])
    q=np.array([[0.,20.,20.]],np.float32)
    tracks=np.array([[[20.,20.]],[[21.,20.]],[[22.,20.]]],np.float32)
    clip=tmp_path/'clip.npz'
    np.savez(clip,image0=image,x=[20.],y=[20.],t=[.005],p=[1.],node_times=gt_times,
             queries=q,tracks=tracks,visibility=np.ones((3,1),np.float32))
    manifest=tmp_path/'tracks.jsonl';manifest.write_text(json.dumps({'file':str(clip)})+'\n')
    cfg={**smoke_cfg['tracker'],'bins':16}
    sample=TrackDataset(manifest,cfg).load(0,'cpu')
    assert sample['video'].shape[1]==16
    assert sample['gt'].shape[1]==3
    np.testing.assert_array_equal(sample['gt_times'],gt_times)


def test_obsolete_five_ms_settings_cannot_be_silently_ignored():
    with pytest.raises(ValueError,match='obsolete'):
        build_representation(stream(),make_bin_times(0,1,5),8,8,{'bins':5,'target_node_dt_s':.005})


def test_old_full_checkpoint_cannot_silently_reuse_new_frontend(monkeypatch,smoke_cfg):
    from tt.engine import build_model
    old={'config':{'tracker':{'event_representation':'mixed_density_stack','channels':5}},'model':{}}
    monkeypatch.setattr(torch,'load',lambda *a,**kw:old)
    with pytest.raises(ValueError,match='Checkpoint event input changed'):
        build_model(smoke_cfg,checkpoint='old_checkpoint.pth')
