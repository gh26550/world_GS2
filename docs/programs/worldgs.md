# 画像解析・メッシュ・配置の内部処理

[全体説明へ戻る](../program_files_ja.md)

## `worldgs/__init__.py`

[ソースを開く](../../worldgs/__init__.py)

Pythonパッケージの入口・パッケージ説明。ここで本生成を起動するものではない。

## `worldgs/alignment_solver.py`

[ソースを開く](../../worldgs/alignment_solver.py)

初期画像との共同配置最適化を解く。疎構造、局所向き候補、時間予算、再開チェックポイントを扱う。

**主要な定義**：`AlignmentBudgetExceeded`、`sparsity`、`robust_cost`、`solve`。

## `worldgs/appearance.py`

[ソースを開く](../../worldgs/appearance.py)

外観合成要求と投影条件をハッシュ化し、合成と検証を管理する。

**主要な定義**：`sha`、`projection_fingerprint`、`synthesize_appearance`、`validate_appearance`。

## `worldgs/appearance_geometry.py`

[ソースを開く](../../worldgs/appearance_geometry.py)

深度条件と視点差を使った外観転写、構造・平面性の検査を行う。

**主要な定義**：`depth_condition`、`pose_distance`、`transfer_appearance`、`geometry_check`、`structural_planarity`、`semantic_support`。

## `worldgs/appearance_models.py`

[ソースを開く](../../worldgs/appearance_models.py)

深度ControlNetとIP-Adapterを使う外観モデルのラッパー。FLUX共有外観の通常入口とは別の補助経路。

**主要な定義**：`AppearanceModels`。

## `worldgs/appearance_reference.py`

[ソースを開く](../../worldgs/appearance_reference.py)

参照画像を外観条件用に前処理する。物体ごとの独立T2I生成ではない。

**主要な定義**：`appearance_atlas`。

## `worldgs/architecture_contract.py`

[ソースを開く](../../worldgs/architecture_contract.py)

窓などの建築要素に、文章だけでなく実体の幾何データがあるか確認する。

**主要な定義**：`window_required`、`require_architecture`、`recover_architecture`、`validate_openings`。

## `worldgs/architecture_masks_worker.py`

[ソースを開く](../../worldgs/architecture_masks_worker.py)

既存の建築マスクを再利用し、不足した対象だけ分割する分離環境用ワーカー。

**主要な定義**：`run`。

## `worldgs/asset_worker.py`

[ソースを開く](../../worldgs/asset_worker.py)

SAM3分割・マスク修正・SAM3D復元を、それぞれ互換性のあるPython環境で実行する。

**主要な定義**：`segment`、`reconstruct`、`repair_masks`。

## `worldgs/attachment_placement.py`

[ソースを開く](../../worldgs/attachment_placement.py)

実際の壁・天井面に対して剛体姿勢と等方スケールを調整し、多点接触と初期画像整合を確認する。

**主要な定義**：`plane_candidates`、`contact_probe`、`refine`、`audit`。

## `worldgs/camera_expansion.py`

[ソースを開く](../../worldgs/camera_expansion.py)

候補不足時に、既存と異なる衝突回避カメラを追加する。

**主要な定義**：`additional_count`、`distinct_pose`、`expansion_candidates`。

## `worldgs/camera_metrics.py`

[ソースを開く](../../worldgs/camera_metrics.py)

通常生成に共通の `camera_quality` を `worldgs/controlled_revision.py` から内容不変で分離した。

**主要な定義**：`camera_quality`。

## `worldgs/contact_sheet.py`

[ソースを開く](../../worldgs/contact_sheet.py)

通常生成に共通の `make_contact` を `worldgs/mesh_pipeline.py` から内容不変で分離した。

**主要な定義**：`make_contact`。

## `worldgs/coverage_sampling.py`

[ソースを開く](../../worldgs/coverage_sampling.py)

点数上限や間引き時にも、物体・空間の表面被覆を残す層化サンプリングを行う。

**主要な定義**：`component_stratified_seed_ids`、`stratified_seed_ids`、`coverage_drop_mask`。

## `worldgs/depth_fusion.py`

[ソースを開く](../../worldgs/depth_fusion.py)

逆深度の尺度合わせ、外れ値除去、RGB-D境界の継ぎ目処理を行う。

**主要な定義**：`align_inverse_depth`、`reject_depth_spikes`、`match_depth_seam`、`feather_color_seam`、`seam_jump`、`refine_prediction`。

## `worldgs/detection_nms.py`

[ソースを開く](../../worldgs/detection_nms.py)

検出候補の重複を抑制し、採用する検出を選ぶ。

**主要な定義**：`select_detections`。

## `worldgs/entity_inventory.py`

[ソースを開く](../../worldgs/entity_inventory.py)

物体・部品の分類、インスタンス重複整理、親子要素の対応付けを行う。

**主要な定義**：`canonical`、`classify`、`_mask`、`overlap`、`merge_detections`、`attach_parts`。

## `worldgs/expansion.py`

[ソースを開く](../../worldgs/expansion.py)

共有RGB-Dを段階的に補完する比較経路。通常のreference-firstメッシュ固定経路とは区別する。

**主要な定義**：`calibrated_depth`、`patch_geometry`、`filter_visibility_conflicts`、`SharedRGBDRenderer`、`expansion_poses`、`direction_prompt`、`generate_expanded_scene`、`repair_depth_scene`。

## `worldgs/external_references.py`

[ソースを開く](../../worldgs/external_references.py)

外部教師パックの検証・取込みと写真生成用ガイドの準備を行う。

**主要な定義**：`digest`、`validate_external`、`import_reference_pack`、`prepare_photograph_guides`。

## `worldgs/front_alignment.py`

[ソースを開く](../../worldgs/front_alignment.py)

初期画像のマスク・深度・カメラ・部屋を使い共同配置を調整し、再投影を監査する。

**主要な定義**：`crop_region`、`source_mask`、`projection`、`box_iou`、`estimate_floor`、`fit_front`、`_fit_front`、`audit_front`、`projection_fingerprint`、`validate_front_audit`、`ensure_front_geometry`、`refit_scene`。

## `worldgs/gaussian_geometry.py`

[ソースを開く](../../worldgs/gaussian_geometry.py)

通常生成に共通の `normal_quaternions` を `worldgs/train_mesh.py` から内容不変で分離した。

**主要な定義**：`normal_quaternions`。

## `worldgs/geometry.py`

[ソースを開く](../../worldgs/geometry.py)

カメラ内部行列、投影・逆投影、深度メッシュ、簡易描画、OBJ保存の基礎演算を提供する。

**主要な定義**：`intrinsics`、`camera`、`lift`、`mesh`、`render_mesh`、`align_depth`、`write_obj`。

## `worldgs/hole_repair.py`

[ソースを開く](../../worldgs/hole_repair.py)

観測の裏付けがある小穴だけを局所補修し、大きな未観測領域や開口を保持する。

**主要な定義**：`supported_patch_points`、`split_long_edges`、`repair_small_mesh_holes`。

## `worldgs/image_openings.py`

[ソースを開く](../../worldgs/image_openings.py)

画像上の開口とカメラ光線から、壁の窓領域を統合する。

**主要な定義**：`project_opening`、`integrate_image_openings`。

## `worldgs/image_plan_stage.py`

[ソースを開く](../../worldgs/image_plan_stage.py)

画像由来の配置案を段階別に検証する。実メッシュがない段階に最終物理判定を課さない。

**主要な定義**：`validate_image_plan`、`mark_image_plan`。

## `worldgs/image_room.py`

[ソースを開く](../../worldgs/image_room.py)

部屋全体の初期画像から観測・物体一覧・切出しを作り、同じ画像に由来するメッシュ復元を準備する。

**主要な定義**：`image_digest`、`checked_box`、`source_crop`、`normalized_label`、`choose_front_detection`、`ground_completed_objects`、`VisualPlanner`、`plan_front`、`completion_views`、`prepare_image_room`、`retry_flat_assets`。

## `worldgs/instance_assignment.py`

[ソースを開く](../../worldgs/instance_assignment.py)

複数物体と候補マスクを、重複や衝突を考慮して全体対応付けする。

**主要な定義**：`assign`。

## `worldgs/instance_segmentation.py`

[ソースを開く](../../worldgs/instance_segmentation.py)

画像全体の分割候補を整理し、正例・負例点による自動再試行を行う。

**主要な定義**：`concept_queries`、`semantic_overlap`、`run`。

## `worldgs/joint_object_placement.py`

[ソースを開く](../../worldgs/joint_object_placement.py)

支持階層と干渉グループを単位に複数物体の剛体配置を共同調整する。

**主要な定義**：`connected_components`、`hierarchy_order`、`coupled_proposals`、`separation_cost`、`refine_joint`。

## `worldgs/joint_visibility_v2.py`

[ソースを開く](../../worldgs/joint_visibility_v2.py)

支持グラフ上のグループを動かし、初期画像の可視領域整合をシーン全体で評価する。

**主要な定義**：`pareto_improves`、`motion`、`repair`。

## `worldgs/layout_consistency.py`

[ソースを開く](../../worldgs/layout_consistency.py)

物体投影、領域ガイド、所有領域、配置の粗い整合性を扱う。

**主要な定義**：`category`、`projected_objects`、`synthesis_regions`、`layout_check`、`layout_contract`、`layout_displacement_loss`、`calibrate_source_parts`、`structure_palette_guide`、`surface_regions`、`ownership_check`、`source_exclusion_mask`。

## `worldgs/layout_observability.py`

[ソースを開く](../../worldgs/layout_observability.py)

単眼から観測できる部屋寸法と不確かな寸法を分け、寸法制約を作る。

**主要な定義**：`policy`、`log_size_bounds`、`dimension_residuals`。

## `worldgs/layout_solver.py`

[ソースを開く](../../worldgs/layout_solver.py)

資産の占有範囲と向きを使う床面配置ソルバー。

**主要な定義**：`solve_positions`。

## `worldgs/learned_references.py`

[ソースを開く](../../worldgs/learned_references.py)

同じメッシュに物理描画した参照画像と初期色を結び付ける。

**主要な定義**：`save_references`。

## `worldgs/learned_scene.py`

[ソースを開く](../../worldgs/learned_scene.py)

モデル環境起動、分割、復元、部屋組立、配置・支持調整、監査、保存をまとめるメッシュ生成の中心。

**主要な定義**：`backend_paths`、`run_worker`、`backend_environment`、`usable_image`、`configured_front_camera`、`learned_cameras`、`generate_images`、`assemble`、`accessory_mask_error`、`fit_supported_accessory`、`_fit_supported_accessory`、`settle_supported_accessory`、`contact_height`、`generate_learned_scene`。

## `worldgs/local_control_worker.py`

[ソースを開く](../../worldgs/local_control_worker.py)

深度をモデル入力に与えるローカル条件付き画像生成ワーカー。

**主要な定義**：`load_model`、`run`。

## `worldgs/local_depth_worker.py`

[ソースを開く](../../worldgs/local_depth_worker.py)

DA3を読み込み、深度とカメラ推定を返すワーカー。

**主要な定義**：`load_model`、`run`。

## `worldgs/local_flux_worker.py`

[ソースを開く](../../worldgs/local_flux_worker.py)

ComfyUI環境でFLUXワークフローとサンプリング設定を構成する。ローカルモデルを使用する。

**主要な定義**：`geometry_appearance_start`、`prune_graph`、`configure_sampling`、`constrain_structure`。

## `worldgs/local_image_server.py`

[ソースを開く](../../worldgs/local_image_server.py)

画像生成要求を逐次処理する常駐プロセス。無制限の先読みを行わない。

## `worldgs/local_model_server.py`

[ソースを開く](../../worldgs/local_model_server.py)

モデルをCPUに保持して再利用し、要求間でGPUを解放する標準入出力ワーカー。

**主要な定義**：`main`。

## `worldgs/local_room.py`

[ソースを開く](../../worldgs/local_room.py)

通常生成の初期画像、プロキシ読込、メッシュ組立と凍結引継ぎ。旧視点別教師生成はexperimentsへ分離した。

**主要な定義**：`sha`、`write`、`load_proxy`、`create_local_proxy`。

## `worldgs/local_runtime.py`

[ソースを開く](../../worldgs/local_runtime.py)

ローカルFLUX画像生成・編集と分離したDA3推定への共通インターフェース。

**主要な定義**：`LocalRuntime`、`np_box`。

## `worldgs/mask_handoff.py`

[ソースを開く](../../worldgs/mask_handoff.py)

元画像マスクをハッシュとともに保存・受渡しし、復元入力が現行か確認する。

**主要な定義**：`file_sha`、`rgb_sha`、`pack_mask`、`persist_masks`、`read_original_mask`、`read_effective_mask`、`export_original_masks`、`reconstruction_signature`、`asset_inputs_current`、`architecture_references`。

## `worldgs/mask_ownership.py`

[ソースを開く](../../worldgs/mask_ownership.py)

正負の点プロンプトと同時所有領域調整を作る。不確かな画素を一方的に割り当てない。

**主要な定義**：`prompt_points`、`joint_ownership`。

## `worldgs/mask_repair.py`

[ソースを開く](../../worldgs/mask_repair.py)

元マスクを保持しながらSAM再試行候補を選び、証拠に基づき有効マスクを修正する。

**主要な定義**：`choose`、`repair`。

## `worldgs/mask_repair_cache.py`

[ソースを開く](../../worldgs/mask_repair_cache.py)

入力・出力・再投影のハッシュに結び付けた修正段階キャッシュ。完了処理の無駄な繰返しを防ぐ。

**主要な定義**：`sha`、`request`、`outputs`、`path_for`、`completed`、`store`。

## `worldgs/mesh_fusion.py`

[ソースを開く](../../worldgs/mesh_fusion.py)

RGB-Dを信頼度付きTSDFで統合し、メッシュ清掃・品質確認・表面点抽出を行う補助経路。

**主要な定義**：`open3d_mesh`、`mesh_quality`、`observation_masks`、`fuse_tsdf`、`clean_fused_mesh`、`surface_points`、`rebuild_mesh_scene`。

## `worldgs/mesh_interference.py`

[ソースを開く](../../worldgs/mesh_interference.py)

実メッシュの接触・交差候補を記録する。候補すべてを意味上の禁止貫通とはみなさない。

**主要な定義**：`CollisionState`、`world_meshes`、`record`。

## `worldgs/mesh_mask_feedback.py`

[ソースを開く](../../worldgs/mesh_mask_feedback.py)

組立→元画像への再投影→限定したマスク修正→影響資産の再復元を共通経路で行う。

**主要な定義**：`assemble_with_feedback`。

## `worldgs/mesh_scene.py`

[ソースを開く](../../worldgs/mesh_scene.py)

立体部品の構築、三角形の可視性付き描画、教師カメラ集合を提供する。

**主要な定義**：`look_at`、`rounded_box`、`build_components`、`MeshRenderer`、`camera_set`、`teacher_camera_set`。

## `worldgs/model_adapter.py`

[ソースを開く](../../worldgs/model_adapter.py)

通常生成に共通の `Models` を `worldgs/pipeline.py` から内容不変で分離した。

**主要な定義**：`Models`。

## `worldgs/modern_detection.py`

[ソースを開く](../../worldgs/modern_detection.py)

SAM3を互換性のある別Python環境で起動する検出窓口。

**主要な定義**：`detect`。

## `worldgs/multicontact_grounding.py`

[ソースを開く](../../worldgs/multicontact_grounding.py)

支持面と複数接点を用い、初期画像の配置を保ちながら接地・姿勢を調整する。

**主要な定義**：`align_normals`、`contacts`、`plane_gaps`、`support_group`、`support_plane`、`Observation`、`refine`。

## `worldgs/object_cameras.py`

[ソースを開く](../../worldgs/object_cameras.py)

物体の見え、輪郭、方向の新規性を考慮して部屋全体を撮るカメラ候補を作る。

**主要な定義**：`area_weights`、`direction_novelty`、`object_camera_plan`、`measure_view`、`ObjectViewSelection`、`verify_focus_visibility`。

## `worldgs/observation_rebase.py`

[ソースを開く](../../worldgs/observation_rebase.py)

初期画像への投影を維持しつつ、観測できない部屋寸法の過大推定を調整する。

**主要な定義**：`rebase`。

## `worldgs/observed_architecture.py`

[ソースを開く](../../worldgs/observed_architecture.py)

画像検出と光線・平面交点から窓やラグを既存プロキシへ追加する。

**主要な定義**：`ray_plane`、`observed_window`、`observed_rug`。

## `worldgs/occlusion_repair.py`

[ソースを開く](../../worldgs/occlusion_repair.py)

新たな干渉を増やさない条件でグループ剛体探索を行い、遮蔽・所有領域を修正する。

**主要な定義**：`acceptable`、`repair_legacy`、`repair`。

## `worldgs/physical_render.py`

[ソースを開く](../../worldgs/physical_render.py)

Blender側でUV付きメッシュ、PBR材質、照明、カメラを使い描画する。

**主要な定義**：`matte_room_finish`、`blender_camera_matrix`、`render`。

## `worldgs/placement_constraints.py`

[ソースを開く](../../worldgs/placement_constraints.py)

支持条件を入力として保持し、派生する接地高さを解決する。

**主要な定義**：`capture`、`bottom_y`、`resolve`。

## `worldgs/ply.py`

[ソースを開く](../../worldgs/ply.py)

Gaussian属性のPLY読書きとバイナリlittle-endian形式変換を扱う。座標変換本体はworldgs3.unity_export。

**主要な定義**：`read_gaussian_ply`、`write_gaussian_ply`、`convert`、`main`。

## `worldgs/prompt_authority.py`

[ソースを開く](../../worldgs/prompt_authority.py)

変更不能な入力プロンプトだけをユーザー要求の根拠にする。観測推論を新しい要求へ昇格させない。

**主要な定義**：`verified_relation`、`apply`、`validate_authority`、`normalize_audit`。

## `worldgs/proxy_completion.py`

[ソースを開く](../../worldgs/proxy_completion.py)

既存プロキシの補完を扱う。reference-firstの凍結引継ぎでは補完編集を行わない。

**主要な定義**：`complete_proxy`。

## `worldgs/reference_cameras.py`

[ソースを開く](../../worldgs/reference_cameras.py)

部屋全体の基準・高密度カメラを作る。安全に置ける実数を扱い、同一姿勢で水増ししない。

**主要な定義**：`benchmark_cameras`、`worldmesh_cameras`、`closest_accepted`、`dense_camera_plan`。

## `worldgs/reference_config.py`

[ソースを開く](../../worldgs/reference_config.py)

参照生成・実験の既定設定を保持する。

## `worldgs/reference_coverage.py`

[ソースを開く](../../worldgs/reference_coverage.py)

粗いメッシュ描画から可視被覆を調べ、教師集合の被覆を保護する。

**主要な定義**：`scaled_intrinsics`、`observed`、`protect_training_coverage`、`audit_planned_coverage`。

## `worldgs/reference_frame.py`

[ソースを開く](../../worldgs/reference_frame.py)

画像寸法を画像自体から取得し、主点位置から幅・高さを誤推定しない。

**主要な定義**：`reference_image_size`。

## `worldgs/reference_geometry.py`

[ソースを開く](../../worldgs/reference_geometry.py)

画像エッジ等を使う参照整合の共通評価。物体名ごとの特例を入れない。

**主要な定義**：`edges`、`assess_reference`。

## `worldgs/relation_transport.py`

[ソースを開く](../../worldgs/relation_transport.py)

関係推論JSON全体、全ID、欠落、重複、再試行、キャッシュを検証し、通信失敗を意味上のunknownと区別する。

**主要な定義**：`RelationTransportError`、`payload`、`validate`、`scene_schema`、`support_schema`、`collect`、`cache_valid`。

## `worldgs/render_utils.py`

[ソースを開く](../../worldgs/render_utils.py)

通常生成に共通の `boundaries` を `worldgs/reference_pipeline.py` から内容不変で分離した。

**主要な定義**：`boundaries`。

## `worldgs/research_placement.py`

[ソースを開く](../../worldgs/research_placement.py)

支持関係付き距離場・集団探索による実験的配置法。先行手法の完全再現や物理シミュレータではない。

**主要な定義**：`CollisionDistance`、`ResearchPlacement`。

## `worldgs/rigid_interference.py`

[ソースを開く](../../worldgs/rigid_interference.py)

支持グループ単位で剛体探索し、元画像マスクを悪化させず干渉の改善を試みる。

**主要な定義**：`descendants`、`rigid_matrix`、`refine_legacy`、`refine`。

## `worldgs/room.py`

[ソースを開く](../../worldgs/room.py)

解析的な部屋・家具足場、可視性、表面テクスチャ、配置書出しを扱う補助実装。

**主要な定義**：`pose_at`、`trajectory`、`make_layout`、`trace`、`surface_coordinates`、`Atlas`、`export_layout`。

## `worldgs/room_calibration.py`

[ソースを開く](../../worldgs/room_calibration.py)

画像平面・深度・カメラの証拠から部屋寸法と配置を推定する。家具を均等に散らす目標は持たない。

**主要な定義**：`vertical_plane`、`camera_pose`、`resize_room`、`prepare`、`prior_only`、`save`、`geometric_residuals`。

## `worldgs/room_cameras.py`

[ソースを開く](../../worldgs/room_cameras.py)

OpenCVのY下向き座標系で安全位置・適応候補・被覆重みを作る。

**主要な定義**：`safe_eye`、`nudge_eye`、`room_camera_plan`、`adaptive_candidates`、`visible_quality`、`coverage_weights`、`augment_coverage`、`rotational_order`。

## `worldgs/room_enclosure.py`

[ソースを開く](../../worldgs/room_enclosure.py)

観測物体を切る壁候補を退け、単眼での部屋境界誤推定を抑える。

**主要な定義**：`containment`、`screen_planes`。

## `worldgs/room_method.py`

[ソースを開く](../../worldgs/room_method.py)

部屋全体の初期画像プロンプト、保護領域、視差監査を定義する。

**主要な定義**：`whole_room_prompt`、`protection_mask`、`parallax_audit`。

## `worldgs/room_verification.py`

[ソースを開く](../../worldgs/room_verification.py)

深度エッジ、輪郭、配置、追加検出を検証する比較経路。

**主要な定義**：`depth_edges`、`verify_depth`、`verify_layout`、`assess_extra_detections`、`camera_context`、`instance_boundaries`。

## `worldgs/runtime.py`

[ソースを開く](../../worldgs/runtime.py)

PyTorchライブラリのパスに空白がないか確認し、CUDAリンク失敗を早期に説明する。

**主要な定義**：`validate_torch_location`。

## `worldgs/sam_detection_worker.py`

[ソースを開く](../../worldgs/sam_detection_worker.py)

SAM3の概念指定から全画像のインスタンスマスクを得る。

**主要な定義**：`load_model`、`run`。

## `worldgs/sam_scene_pose.py`

[ソースを開く](../../worldgs/sam_scene_pose.py)

SAM3Dの標準姿勢メッシュを共有カメラ・ワールド座標へ変換し、初期配置する。

**主要な定義**：`camera_mesh`、`initialize`。

## `worldgs/scene_contract.py`

[ソースを開く](../../worldgs/scene_contract.py)

画像証拠IDと許容する関係語彙を固定し、推論・検出の対応を保つ。

**主要な定義**：`relation_prefix`、`permits_relation_token`、`relation_logits_processor`、`label_family`、`identify_grounding`、`bind_evidence`、`evidence_covered`。

## `worldgs/scene_mask_audit.py`

[ソースを開く](../../worldgs/scene_mask_audit.py)

画像全体のマスク欠落・重複と、メッシュ再投影の可視領域を監査する。

**主要な定義**：`collect`、`mask_report`、`audit_masks`、`compare_visible`、`audit_mesh`。

## `worldgs/scene_plan.py`

[ソースを開く](../../worldgs/scene_plan.py)

プロンプトの明示的な物体一覧を作る補助プランナー。画像由来の観測一覧とは分離する。

**主要な定義**：`requirements`、`plan_scene`。

## `worldgs/scene_policy.py`

[ソースを開く](../../worldgs/scene_policy.py)

初期画像とメッシュの変更不能スナップショットを作り、安全に再開する。

**主要な定義**：`reference_snapshot`、`resume_reference_snapshot`。

## `worldgs/scene_relations.py`

[ソースを開く](../../worldgs/scene_relations.py)

画像から復元単位・支持・取り付け関係を推定し、全IDの採用・保留を記録して組立へ渡す。

**主要な定義**：`normalize`、`infer`、`apply`、`prepare`、`load_reconstruction_plan`。

## `worldgs/semantic_plan.py`

[ソースを開く](../../worldgs/semantic_plan.py)

LLM配置案のJSON解析、支持・サイズ・窓の正規化と段階に応じた検証を提供する。

**主要な定義**：`complete_json_object`、`extract_json`、`normalize_support_relations`、`normalize_size_locks`、`normalize_window`、`resolve_supports`、`object_bounds`、`validate_plan`、`repair_layout`、`plan_with_llm`。

## `worldgs/silhouette_fit.py`

[ソースを開く](../../worldgs/silhouette_fit.py)

可視マスクを使い、剛体姿勢と等方スケールを調整する。

**主要な定義**：`refine`。

## `worldgs/silhouette_repair.py`

[ソースを開く](../../worldgs/silhouette_repair.py)

初期画像への可視シルエットを使う、範囲を限定した配置修正。

**主要な定義**：`optimize_visible_pose`、`repair_scene`。

## `worldgs/source_layout_guard.py`

[ソースを開く](../../worldgs/source_layout_guard.py)

共同変形の前後で画面上の配置証拠を比較し、初期構図を保つ。

**主要な定義**：`measure`、`preserves`。

## `worldgs/support_evidence.py`

[ソースを開く](../../worldgs/support_evidence.py)

画像由来の支持・取り付け仮説を扱う。仮説はユーザーの追加要求ではない。

**主要な定義**：`normalize`、`infer`、`apply`、`fit_inferred_priors`、`mark_geometry_unresolved`。

## `worldgs/support_reassessment.py`

[ソースを開く](../../worldgs/support_reassessment.py)

同じ初期画像と実形状で未解決の支持関係を再検討する。

**主要な定義**：`SourceAgreement`、`architecture_context`、`candidates`、`reassess`。

## `worldgs/surface_appearance.py`

[ソースを開く](../../worldgs/surface_appearance.py)

三角形局所に外観を記憶し、生成結果を3D表面上で共有する。

**主要な定義**：`SurfaceAppearance`。

## `worldgs/teacher_geometry.py`

[ソースを開く](../../worldgs/teacher_geometry.py)

教師メッシュ、配置、表面サンプル、構造の共通検証を提供する。

**主要な定義**：`validate_layout`、`mesh_digest`、`sample_teacher_surface`、`structure_report`。

## `worldgs/visible_inventory.py`

[ソースを開く](../../worldgs/visible_inventory.py)

初期画像の物体一覧を発見・検出し、一覧や資産から重要要素が落ちていないか監査する。

**主要な定義**：`validate_inventory`、`discover`、`ground`、`missing_objects`、`audit_assets`、`audit_scene_elements`、`inventory_discrepancies`。

## `worldgs/window_geometry.py`

[ソースを開く](../../worldgs/window_geometry.py)

壁の開口と不透明な外側形状を明示的に構築する。

**主要な定義**：`window_bounds`、`add_window`。

## `worldgs/evidence_binding_repair.py`

[ソースを開く](../../worldgs/evidence_binding_repair.py)

同じ検出IDを複数物体が参照した場合に限り、ID対応だけを最大2回再推論する。全物体と配置・支持条件を保ち、一対一対応の検証後に適用する。

## `worldgs/reconstruction_preflight.py`

[ソースを開く](../../worldgs/reconstruction_preflight.py)

全復元入力の寸法・出所・重複を検査し、同じ初期画像からの再分割と共有復元単位への整理を行う。復元済み入力を保ち、未解決は記録して停止する。
