"""Slice plotting uses consistent annotations and can stay notebook-only."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
import anndata as ad
import numpy as np
import pandas as pd
from stitch_core import plot_slices
from stitch_core.configs.experiment import ExperimentConfig, DataConfig, SliceTask, OutputConfig


def test_slice_annotations_palette_zoom_and_inline_output(tmp_path):
    config = ExperimentConfig(
        data=DataConfig(path=tmp_path / "input.h5ad", spatial_key="spatial", slice_key="slice", label_key="class"),
        task=SliceTask(source="S36", target="S37", times=(.5,)), autoencoder=None,
        outputs=OutputConfig(gene_checkpoint=tmp_path / "gene.pth", generated_dir=tmp_path))
    config.runtime.work_root = tmp_path
    observed = ad.AnnData(np.zeros((4, 1)), obs=pd.DataFrame(
        {"slice": ["S36", "S36", "S37", "S37"],
         "class": ["01 IT-ET Glut", "04 DG-IMN Glut"] * 2}, index=list("abcd")))
    observed.obsm["spatial"] = np.array([[3.3, 2.], [4., 2.5], [3.5, 2.], [4.5, 2.5]])
    virtual = observed[:2].copy()
    fig = plot_slices(observed, {.5: virtual}, config, label_key="class",
                      palette="merfish_class", point_size=1.5,
                      zoom_bounds=(3.2, 5.6, 1.6, 3.1), zoom_point_size=2.25,
                      show_axes=False, show_legend=True)
    assert len(fig.axes) == 6
    expected = [to_rgba("#4DB6AC"), to_rgba("#6200EA")]
    for main, zoom in zip(fig.axes[:3], fig.axes[3:]):
        np.testing.assert_allclose(main.collections[0].get_facecolors(), expected)
        np.testing.assert_allclose(zoom.collections[0].get_facecolors(), expected)
        np.testing.assert_allclose(main.collections[0].get_sizes(), [1.5])
        np.testing.assert_allclose(zoom.collections[0].get_sizes(), [2.25])
        np.testing.assert_allclose(zoom.get_xlim(), [3.2, 5.6])
        np.testing.assert_allclose(zoom.get_ylim(), [1.6, 3.1])
    assert {text.get_text() for text in fig.legends[0].texts} == set(observed.obs['class'])
    assert list(tmp_path.iterdir()) == []
    plt.close(fig)
    fig = plot_slices(observed, {.5: virtual}, config)
    assert len(fig.axes) == 3
    np.testing.assert_allclose(fig.axes[0].get_xlim(), fig.axes[2].get_xlim())
    plt.close(fig)


def test_xenium_palette_preserves_original_string_category_order(tmp_path):
    from PIL import Image
    from types import SimpleNamespace
    from stitch_core import plot_repair
    names = [str(i) for i in range(1, 29)]
    observed = ad.AnnData(np.zeros((28, 1)), obs=pd.DataFrame(
        {"label": names, "mask": [False]*27+[True]}, index=names))
    observed.obsm['spatial'] = np.column_stack((np.arange(28),np.arange(28)))
    observed.uns['rasterization_metadata'] = dict(x_min=0,y_min=0,w=28,h=28,pixel_size=1)
    generated = observed[[11]].copy()
    generated.obs['label'] = ['12.0']
    image = tmp_path/'density.png'
    Image.fromarray(np.zeros((28,28),dtype=np.uint8)).save(image)
    config = SimpleNamespace(task=SimpleNamespace(mask_key='mask'),
        data=SimpleNamespace(spatial_key='spatial'),repair=SimpleNamespace(filled_image=image),resolve=lambda p:p)
    figure = plot_repair(observed,generated,config,label_key='label')
    # Original plot_context_cells.py legend: 10 cyan, 11 magenta, 12 coral red.
    colors = figure.axes[0].collections[0].get_facecolors()
    np.testing.assert_allclose(colors[9],to_rgba('#1CE6FF'))
    np.testing.assert_allclose(colors[10],to_rgba('#FF34FF'))
    np.testing.assert_allclose(colors[11],to_rgba('#FF4A46'))
    np.testing.assert_allclose(figure.axes[3].collections[1].get_facecolors()[0],colors[11])
    assert generated.obs['label'].iloc[0]=='12.0'
    assert figure.axes[0].yaxis_inverted()
    assert len(figure.axes)==4
    plt.close(figure)


def _small_data():
    data = ad.AnnData(np.arange(8, dtype=float).reshape(4,2),
        obs=pd.DataFrame({'class':pd.Categorical(['B','A','B','A'],categories=['A','B','C']),
                          'slice':['S0','S0','S1','S1'], 'mask':[False,False,True,True],
                          'score':[0.,1.,2.,3.]}, index=list('abcd')),
        var=pd.DataFrame(index=['g1','g2']))
    data.obsm['spatial'] = np.array([[0.,0.,0.],[1.,1.,1.],[2.,2.,2.],[3.,3.,3.]])
    return data


def test_existing_axes_sparse_layer_and_shared_norm_do_not_mutate_inputs(tmp_path):
    import scipy.sparse as sp
    from matplotlib.colors import Normalize
    from stitch_core import plot_spatial_panels
    a = _small_data()
    a.layers['counts'] = sp.csr_matrix(a.X*10)
    before = a.copy()
    f, axes = plt.subplots(1,2)
    norm = Normalize(0,100)
    returned = plot_spatial_panels([a,a[:2]], axes=axes, gene='g1', layer='counts',
        norm=norm, alpha=.2, point_size=7, cmap='magma', invert_y=True,
        save=tmp_path/'expression.svg')
    assert returned is f
    for ax in axes:
        artist = ax.collections[0]
        assert artist.norm is norm
        assert artist.get_alpha()==.2
        assert ax.yaxis_inverted()
        np.testing.assert_array_equal(artist.get_sizes(), [7])
    np.testing.assert_array_equal(axes[0].collections[0].get_array(), [0,20,40,60])
    pd.testing.assert_frame_equal(a.obs,before.obs)
    np.testing.assert_array_equal(a.X,before.X)
    assert a.uns==before.uns and (tmp_path/'expression.svg').exists()
    plt.close(f)


def test_palette_reuse_saved_colors_unknowns_and_missing_mapping():
    import pytest
    from stitch_core import resolve_palette, plot_spatial_panels
    a = _small_data()
    a.uns['class_colors'] = ['red','green','blue']
    colors = resolve_palette(a,'class')
    assert colors['A']=='red' and colors['B']=='green'
    assert resolve_palette(a[:1],'class')['B']=='green'
    with pytest.raises(ValueError,match='Palette has no colors'):
        plot_spatial_panels(a,label_key='class',palette={'A':'red'})
    a.obs['class'] = ['A',None,'Unknown','A']
    a.uns.clear()
    f=plot_spatial_panels(a,label_key='class',palette={'A':'red'},na_color='yellow')
    np.testing.assert_allclose(f.axes[0].collections[0].get_facecolors()[1],to_rgba('yellow'))
    np.testing.assert_allclose(f.axes[0].collections[0].get_facecolors()[2],to_rgba('yellow'))
    plt.close(f)


def test_config_free_slices_and_repair_honor_the_same_parameters():
    from stitch_core import plot_slices, plot_repair
    a=_small_data()
    f=plot_slices(a,{.5:a[:2]},source='S0',target='S1',slice_key='slice',label_key='class',
        palette={'A':'red','B':'green'},show_axes=False,zoom_bounds=(0,2,0,2))
    assert len(f.axes)==6
    plt.close(f)
    f,axes=plt.subplots(1,3)
    result=plot_repair(a,a[:1],mask_key='mask',density_image=np.zeros((4,4)),extent=(0,4,0,4),
        axes=axes,point_size=11,invert_y=True,alpha=.3)
    assert result is f and all(ax.yaxis_inverted() for ax in axes)
    assert axes[0].collections[0].get_alpha()==.3
    np.testing.assert_array_equal(axes[0].collections[0].get_sizes(),[11])
    plt.close(f)


def test_layout_empty_panel_raw_expression_and_numeric_obs():
    from stitch_core import plot_spatial_panels
    a=_small_data()
    a.raw=a.copy();a.X=np.zeros_like(a.X)
    f=plot_spatial_panels([a,a[:0],a],gene='g2',use_raw=True,ncols=2,colorbar=False)
    assert len(f.axes)==4 and not f.axes[3].axison
    np.testing.assert_array_equal(f.axes[0].collections[0].get_array(),[1,3,5,7])
    plt.close(f)
    f=plot_spatial_panels(a,color='score',vmin=0,vmax=10)
    assert f.axes[0].collections[0].norm.vmax==10
    plt.close(f)


def test_umap_reuses_saved_embedding_without_compute(monkeypatch):
    import stitch_core.plotting as plotting
    a=_small_data();a.obsm['X_umap']=a.obsm['spatial'][:,:2].copy()
    before=a.copy()
    def unexpected_compute(*args,**kwargs):
        raise AssertionError('Restyling must not recompute an existing embedding')
    monkeypatch.setattr(plotting,'compute_latent_umap',unexpected_compute)
    f,result=plotting.plot_latent_umap(a,slice_key='slice',slice_names=['S0','S1'],point_size=6)
    np.testing.assert_array_equal(result.obsm['X_umap'],a.obsm['X_umap'])
    assert 'Slice_Label' not in a.obs and 'Slice_Label' in result.obs
    pd.testing.assert_frame_equal(a.obs,before.obs)
    plt.close(f)


def test_compute_umap_matches_scanpy_and_preserves_input():
    import scanpy as sc
    from stitch_core import compute_latent_umap
    a=ad.AnnData(np.ones((20,2)))
    a.obsm['latent']=np.random.default_rng(7).normal(size=(20,4))
    expected=a.copy()
    sc.pp.neighbors(expected,n_neighbors=4,use_rep='latent',random_state=3)
    sc.tl.umap(expected,min_dist=.2,spread=1.,random_state=3)
    result=compute_latent_umap(a,neighbors=4,min_dist=.2,random_state=3)
    np.testing.assert_allclose(result.obsm['X_umap'],expected.obsm['X_umap'])
    assert 'X_umap' not in a.obsm and 'neighbors' not in a.uns


def test_coordinate_loader_preserves_saved_palette_without_expression(tmp_path):
    from stitch_core import load_atlas_coordinates, resolve_palette
    a=_small_data();a.uns['class_colors']=['red','green','blue']
    path=tmp_path/'saved.h5ad';a.write_h5ad(path)
    result=load_atlas_coordinates([path],label_key='class')
    assert result.n_vars==0 and result.n_obs==a.n_obs
    assert resolve_palette(result,'class')['B']=='green'
    np.testing.assert_array_equal(result.obsm['spatial'],a.obsm['spatial'])


def test_atlas_custom_cuts_one_read_empty_sections_and_local_rng(tmp_path,monkeypatch):
    import h5py
    from stitch_core import plot_atlas_sections
    a=_small_data();path=tmp_path/'chunk.h5ad';a.write_h5ad(path)
    original=h5py.File;opened=[]
    def record(name,*args,**kwargs):
        if str(name)==str(path):opened.append(name)
        return original(name,*args,**kwargs)
    monkeypatch.setattr(h5py,'File',record)
    state=np.random.get_state()
    figure=plt.figure()
    overview_axis=figure.add_subplot(131,projection='3d')
    section_axes=[figure.add_subplot(132),figure.add_subplot(133)]
    first,second,data=plot_atlas_sections([path],label_key='class',palette={'A':'red','B':'green'},
        positions=[1,99],planes=['coronal','sagittal'],max_points_per_chunk=2,random_state=17,
        return_data=True,overview_title='Custom data',point_size=9,axes=(overview_axis,section_axes))
    assert first is second is figure
    assert len(opened)==1
    assert len(data['overview'])==2 and len(data['sections'][0])==1 and len(data['sections'][1])==0
    np.testing.assert_array_equal(data['sections'][0].obsm['spatial'],[[1,1,1]])
    assert any(t.get_text()=='No cells in section' for t in section_axes[1].texts)
    np.testing.assert_array_equal(section_axes[0].collections[0].get_sizes(),[9])
    after=np.random.get_state()
    assert state[0]==after[0] and state[2:]==after[2:]
    np.testing.assert_array_equal(state[1],after[1])
    plt.close(first);plt.close(second)


def test_gap_methods_and_gaps_are_not_hardcoded():
    import stitch_core.plotting as plotting
    rows=[];pcc=[]
    for mode in ['STITCH','Baseline']:
        for gap in [1,5]:
            for i in [0,1]:
                rows.append(dict(Mode=mode,Gap_Size=gap,Slice=str(i),RF_Acc=.7+.01*i,
                    RF_ARI=.5,RF_NMI=.6,Raw_MSE=.2,Chamfer_Dist=.1,Hausdorff=.3,Hausdorff_95=.2))
                for metric in ['Cell PCC','Gene PCC']:
                    pcc.append(dict(Mode=mode,Gap_Size=gap,Space='Gene Raw',Metric=metric,Value=.8+.01*i))
    before=matplotlib.rcParams.copy()
    first,second=plotting.plot_gap_metrics(pd.DataFrame(rows),pd.DataFrame(pcc))
    assert {x.get_label() for x in first.axes[0].containers}=={'STITCH','Baseline'}
    np.testing.assert_array_equal(first.axes[0].get_xticks(),[1,5])
    assert matplotlib.rcParams==before
    plt.close(first);plt.close(second)
