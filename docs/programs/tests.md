# 回帰テスト

[全体説明へ戻る](../program_files_ja.md)

以下は実際のソースから抽出した関数・クラスと、その役割です。関数一覧はファイル直下の定義を示し、内部の補助関数・クラスメソッドは省略しています。

## `tests/fixtures/relation_array_36.json`

[ソースを開く](../../tests/fixtures/relation_array_36.json)

36物体の関係推論が配列で返った実例のテスト入力。全件を読めることの回帰確認に使う。

## `tests/fixtures/support_response_truncated.txt`

[ソースを開く](../../tests/fixtures/support_response_truncated.txt)

途中で途切れた支持推論応答のテスト入力。通信・解析失敗をunknown扱いで通さないことを確認する。

## `tests/test_active_repair.py`

[ソースを開く](../../tests/test_active_repair.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**検証項目（テスト関数名）**：`test_local_repair_preserves_disconnected_thin_part`、`test_empty_candidate_cannot_remove_object`、`test_no_conflict_no_edit`、`test_no_sacrifice_other_object`、`test_effective_mask_requires_provenance_and_keeps_original`。

**コード上の内部参照**：[worldgs/mask_handoff.py](../../worldgs/mask_handoff.py)、[worldgs/mask_repair.py](../../worldgs/mask_repair.py)、[worldgs/occlusion_repair.py](../../worldgs/occlusion_repair.py)。

## `tests/test_alignment_solver.py`

[ソースを開く](../../tests/test_alignment_solver.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**検証項目（テスト関数名）**：`test_complete_checkpoint_reuses_identical_solution`、`test_budget_stops_without_quality_pass_and_resumes`、`test_different_signature_does_not_reuse_saved_scene`、`test_shared_scale_and_original_relations_are_not_independent`、`test_robust_cost_matches_scipy_soft_l1_definition`。

**コード上の内部参照**：[worldgs/alignment_solver.py](../../worldgs/alignment_solver.py)。

## `tests/test_appearance_policy.py`

[ソースを開く](../../tests/test_appearance_policy.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**検証項目（テスト関数名）**：`test_real_black_is_supervised_and_invalid_geometry_is_not`、`test_invalid_pixels_do_not_dilute_loss`、`test_no_hidden_reference_or_teacher_bias`、`test_fixed_geometry_digest_detects_change`、`test_mesh_is_preserved_and_budget_is_explicit`、`test_zero_budget_uses_surface_density`。

**コード上の内部参照**：[worldgs3/policy.py](../../worldgs3/policy.py)、[worldgs3/sampling.py](../../worldgs3/sampling.py)。

## `tests/test_architecture_contract.py`

[ソースを開く](../../tests/test_architecture_contract.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**検証項目（テスト関数名）**：`test_ledger_without_geometry_is_not_enough`、`test_recovery_changes_only_missing_architecture`、`test_existing_geometry_does_not_get_regenerated`、`test_invalid_repair_is_rejected_without_clipping`、`test_no_window_requirement_adds_no_window`、`test_unsupported_representation_stays_a_failure`、`test_confirmed_image_window_requires_geometry`。

**コード上の内部参照**：[worldgs/architecture_contract.py](../../worldgs/architecture_contract.py)。

## `tests/test_camera_shortfall.py`

[ソースを開く](../../tests/test_camera_shortfall.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**検証項目（テスト関数名）**：`test_dense_partial_is_explicit_and_strict_remains_default`、`test_context_shortage_still_reaches_expansion`。

**コード上の内部参照**：[worldgs/object_cameras.py](../../worldgs/object_cameras.py)、[worldgs/reference_cameras.py](../../worldgs/reference_cameras.py)。

## `tests/test_coherent_reference.py`

[ソースを開く](../../tests/test_coherent_reference.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**検証項目（テスト関数名）**：`test_plane_material_is_continuous_and_robust_to_wrong_pixel`、`test_floor_material_is_a_world_coordinate_function`、`test_texels_stay_on_original_triangle_without_geometry_change`。

**コード上の内部参照**：[worldgs3/coherent_reference.py](../../worldgs3/coherent_reference.py)、[worldgs3/shared_surface.py](../../worldgs3/shared_surface.py)。

## `tests/test_contact_footprint.py`

[ソースを開く](../../tests/test_contact_footprint.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**検証項目（テスト関数名）**：`test_overhanging_shade_is_not_the_contact_base`、`test_actual_unsupported_base_still_fails`、`test_local_placement_repairs_edge_overhang`、`test_projected_mask_loss_detects_small_displacement`。

**コード上の内部参照**：[worldgs/front_alignment.py](../../worldgs/front_alignment.py)、[worldgs/learned_scene.py](../../worldgs/learned_scene.py)、[worldgs/mesh_scene.py](../../worldgs/mesh_scene.py)。

## `tests/test_detection_backend_path.py`

[ソースを開く](../../tests/test_detection_backend_path.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**検証項目（テスト関数名）**：`test_request_uses_configured_backend`、`test_default_points_to_this_project`。

**コード上の内部参照**：[worldgs/modern_detection.py](../../worldgs/modern_detection.py)。

## `tests/test_entity_inventory.py`

[ソースを開く](../../tests/test_entity_inventory.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**検証項目（テスト関数名）**：`test_alias_plural`、`test_floor_material_context`、`test_entities_and_parts`、`test_hallucinated_attributes`、`test_partial_mask_bbox_dedup_is_symmetric`、`test_disjoint_masks_survive_overlapping_boxes`、`test_parent_mask_ownership`、`test_parented_pot_and_standalone_pot`、`test_noisy_count_does_not_become_verified_requirement`、`test_legacy_verified_counts_remain_required`。

**コード上の内部参照**：[worldgs/entity_inventory.py](../../worldgs/entity_inventory.py)、[worldgs/visible_inventory.py](../../worldgs/visible_inventory.py)。

## `tests/test_evaluation_recovery.py`

[ソースを開く](../../tests/test_evaluation_recovery.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**検証項目（テスト関数名）**：`test_copy_preserves_binary_inputs_and_rebases_metadata_only`。

## `tests/test_evidence_specificity.py`

[ソースを開く](../../tests/test_evidence_specificity.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**検証項目（テスト関数名）**：`test_specific_observation_retained`、`test_unrelated_identity_still_rejected`、`test_no_broadening_part_to_whole`。

**コード上の内部参照**：[worldgs/scene_contract.py](../../worldgs/scene_contract.py)。

## `tests/test_generality_evaluation.py`

[ソースを開く](../../tests/test_generality_evaluation.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**検証項目（テスト関数名）**：`test_config_mutation_invalidates_fingerprint`、`test_static_templates_are_included_in_freeze_manifest`、`test_camera_identity_checks_intrinsics_as_well_as_pose`、`test_progress_reports_scaffold_failure_not_starting`。

## `tests/test_hotel_v2.py`

[ソースを開く](../../tests/test_hotel_v2.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**検証項目（テスト関数名）**：`test_budget_and_mesh_anchors`、`test_budget_cannot_drop_components`、`test_only_observed_texels_are_painted`、`test_joint_motion_is_uniform_and_source_nonregression`、`test_floor_never_inherits_observed_object_or_window_pixels`、`test_wall_does_not_exclude_itself_but_excludes_objects`、`test_error_increases_density_demand_without_dropping_unseen_faces`、`test_zero_error_is_finite_uniform_demand`。

**コード上の内部参照**：[worldgs/joint_visibility_v2.py](../../worldgs/joint_visibility_v2.py)、[worldgs3/adaptive_surface_v2.py](../../worldgs3/adaptive_surface_v2.py)、[worldgs3/observed_detail_v2.py](../../worldgs3/observed_detail_v2.py)、[worldgs3/shared_surface.py](../../worldgs3/shared_surface.py)。

## `tests/test_image_openings.py`

[ソースを開く](../../tests/test_image_openings.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**検証項目（テスト関数名）**：`test_back_wall_from_image_rays`、`test_side_wall_selected_instead_of_fixed_back_wall`、`test_ceiling_view_does_not_invent_window_wall`。

**コード上の内部参照**：[worldgs/image_openings.py](../../worldgs/image_openings.py)。

## `tests/test_image_plan_stage.py`

[ソースを開く](../../tests/test_image_plan_stage.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**検証項目（テスト関数名）**：`test_overlap_does_not_reject_unfitted_image_prior`、`test_bad_numbers_still_rejected`、`test_duplicate_ids_still_rejected`、`test_postfit_and_nonimage_checks_remain_strict`。

**コード上の内部参照**：[worldgs/image_plan_stage.py](../../worldgs/image_plan_stage.py)、[worldgs/semantic_plan.py](../../worldgs/semantic_plan.py)。

## `tests/test_immutable_resume.py`

[ソースを開く](../../tests/test_immutable_resume.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**検証項目（テスト関数名）**：`test_resume_independent_of_mutable_workspace`、`test_modified_mesh_is_never_reused`、`test_changed_request_rejected`、`test_downstream_geometry_must_agree`。

**コード上の内部参照**：[worldgs/image_room.py](../../worldgs/image_room.py)、[worldgs/scene_policy.py](../../worldgs/scene_policy.py)。

## `tests/test_instance_assignment.py`

[ソースを開く](../../tests/test_instance_assignment.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**検証項目（テスト関数名）**：`test_selects_alternative_instead_of_posthoc_conflict_failure`、`test_real_conflict_still_rejected`、`test_quality_gate_not_relaxed`。

**コード上の内部参照**：[worldgs/instance_assignment.py](../../worldgs/instance_assignment.py)。

## `tests/test_layout_observability.py`

[ソースを開く](../../tests/test_layout_observability.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**検証項目（テスト関数名）**：`test_one_side_cannot_define_room_width`、`test_opposing_sides_enable_width_but_not_hidden_height`、`test_no_walls_retains_priors_without_free_camera_rotation`、`test_less_evidence_never_widens_unknown_axis_search`、`test_source_layout_is_fit_without_expanding_unobserved_room`、`test_one_visible_wall_sets_camera_offset_not_an_extra_room_width`、`test_missing_floor_uses_prior_only_instead_of_free_joint_expansion`。

**コード上の内部参照**：[worldgs/front_alignment.py](../../worldgs/front_alignment.py)、[worldgs/geometry.py](../../worldgs/geometry.py)、[worldgs/layout_observability.py](../../worldgs/layout_observability.py)、[worldgs/mesh_scene.py](../../worldgs/mesh_scene.py)、[worldgs/room_calibration.py](../../worldgs/room_calibration.py)。

## `tests/test_mask_handoff.py`

[ソースを開く](../../tests/test_mask_handoff.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**検証項目（テスト関数名）**：`test_lossless_handoff_including_thin_features`、`test_segment_worker_never_loads_model_for_original_masks`、`test_changed_image_is_rejected`、`test_changed_mask_is_rejected`、`test_missing_original_does_not_fall_back_to_box`、`test_old_comparison_masks_are_not_upsampled`、`test_duplicate_detection_id_rejected`、`test_signature_tracks_inputs_and_seed`、`test_full_mask_tampering_fails_alignment`、`test_outer_cache_rejects_changed_inputs`、`test_signature_tracks_original_image_and_mask`、`test_architecture_masks_reused_without_loading_model`、`test_same_source_reuses_depth_and_pointmap`、`test_changed_model_invalidates_depth`。

**コード上の内部参照**：[worldgs/front_alignment.py](../../worldgs/front_alignment.py)、[worldgs/mask_handoff.py](../../worldgs/mask_handoff.py)。

## `tests/test_mask_repair_cache.py`

[ソースを開く](../../tests/test_mask_repair_cache.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**検証項目（テスト関数名）**：`test_exact_completed_stage_is_reused_and_projection_requires_new_stage`、`test_changed_mask_cannot_reuse_cached_output`、`test_legacy_reuse_requires_all_exact_reconstruction_signatures`。

**コード上の内部参照**：[worldgs/mask_handoff.py](../../worldgs/mask_handoff.py)、[worldgs/mask_repair_cache.py](../../worldgs/mask_repair_cache.py)。

## `tests/test_mesh_interference.py`

[ソースを開く](../../tests/test_mesh_interference.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**検証項目（テスト関数名）**：`test_support_contact_and_other_intersection_are_distinct`、`test_support_group_search_works_with_nonfloor_child`、`test_unresolved_is_recorded_without_forced_change`、`test_inspection_runs_without_silhouette_flag`、`test_aabb_overlap_without_mesh_contact_is_not_candidate`、`test_joint_progress_preserves_aggregate_source_silhouette`、`test_both_objects_must_move_in_narrow_room`、`test_connected_chain_includes_all_three_objects`。

**コード上の内部参照**：[worldgs/joint_object_placement.py](../../worldgs/joint_object_placement.py)、[worldgs/mesh_interference.py](../../worldgs/mesh_interference.py)、[worldgs/mesh_scene.py](../../worldgs/mesh_scene.py)、[worldgs/rigid_interference.py](../../worldgs/rigid_interference.py)。

## `tests/test_multicontact_grounding.py`

[ソースを開く](../../tests/test_multicontact_grounding.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**検証項目（テスト関数名）**：`test_tilted_four_supports_level_without_mesh_warp`、`test_same_source_transform_preserves_relative_metric`、`test_gravity_is_applied_in_camera_frame_before_view_yaw`、`test_non_coplanar_bottoms_are_not_forced_to_pass`、`test_continuous_flat_base_supported`、`test_unknown_attachment_not_dragged_with_support_hypothesis`、`test_layout_guard_rejects_source_position_shift`。

**コード上の内部参照**：[worldgs/multicontact_grounding.py](../../worldgs/multicontact_grounding.py)。

## `tests/test_observation_rebase.py`

[ソースを開く](../../tests/test_observation_rebase.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**検証項目（テスト関数名）**：`test_shrink_unobserved_extents_preserves_projection_and_object_relations`、`test_absent_walls_use_prior_without_moving_objects_relative_to_camera`、`test_metric_object_dimensions_are_not_rescaled`、`test_expansion_only_when_geometry_cannot_fit_prior_is_reported`、`test_ceiling_attachment_is_preserved_when_no_ceiling_plane_is_detected`、`test_source_opening_on_side_wall_does_not_require_invented_back_window`、`test_source_opening_outside_room_remains_invalid`、`test_legacy_opening_clearance_is_kept_without_clipping_window`、`test_legacy_aperture_minimums_are_not_broken_by_unit_conversion`、`test_right_only_wall_uses_mirrored_common_frame`、`test_two_observed_side_walls_are_not_cropped_to_prior`、`test_explicit_inactive_calibration_keeps_room_and_furniture`。

**コード上の内部参照**：[worldgs/architecture_contract.py](../../worldgs/architecture_contract.py)、[worldgs/geometry.py](../../worldgs/geometry.py)、[worldgs/observation_rebase.py](../../worldgs/observation_rebase.py)、[worldgs/room_calibration.py](../../worldgs/room_calibration.py)、[worldgs/window_geometry.py](../../worldgs/window_geometry.py)。

## `tests/test_placement_constraints.py`

[ソースを開く](../../tests/test_placement_constraints.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**検証項目（テスト関数名）**：`test_parent_contact_survives_parent_dimension_update`、`test_ceiling_contact_survives_own_dimension_update`、`test_no_reanchoring_to_make_unknown_height_fit`、`test_prompt_numeric_is_not_overridden`、`test_unverified_fixed_height_is_rejected`、`test_support_levels_are_recomputed_not_reshaped`、`test_optimization_overrides_do_not_mutate_input`、`test_floor_contact_unchanged_for_arbitrary_names`。

**コード上の内部参照**：[worldgs/placement_constraints.py](../../worldgs/placement_constraints.py)。

## `tests/test_planner_output.py`

[ソースを開く](../../tests/test_planner_output.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**検証項目（テスト関数名）**：`test_string_braces_are_not_end`、`test_closed_fenced_json`、`test_truncation_is_not_repaired`、`test_invalid_control_character_still_fails`。

**コード上の内部参照**：[worldgs/semantic_plan.py](../../worldgs/semantic_plan.py)。

## `tests/test_prompt_authority.py`

[ソースを開く](../../tests/test_prompt_authority.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**検証項目（テスト関数名）**：`test_original_prompt_is_not_augmented`、`test_inferred_relation_is_not_a_mandatory_condition`、`test_exact_quote_can_authorize_a_relation`、`test_fabricated_or_irrelevant_quote_is_not_enough`、`test_injection_of_a_new_requirement_is_rejected`、`test_string_and_dictionary_existing_ids_are_not_missing`、`test_real_prompt_discrepancy_is_visible_not_claimed_pass`、`test_evidence_does_not_become_a_requirement`、`test_original_prompt_cannot_change_after_capture`、`test_production_front_generation_receives_exact_original_prompt`。

**コード上の内部参照**：[worldgs/local_room.py](../../worldgs/local_room.py)、[worldgs/prompt_authority.py](../../worldgs/prompt_authority.py)、[worldgs/room_method.py](../../worldgs/room_method.py)、[worldgs/scene_contract.py](../../worldgs/scene_contract.py)。

## `tests/test_provisional_support_bounds.py`

[ソースを開く](../../tests/test_provisional_support_bounds.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**検証項目（テスト関数名）**：`test_only_supported_provisional_bounds_are_deferred`、`test_root_outside_still_rejected`、`test_invalid_child_geometry_still_rejected`。

**コード上の内部参照**：[worldgs/semantic_plan.py](../../worldgs/semantic_plan.py)。

## `tests/test_reference_first.py`

[ソースを開く](../../tests/test_reference_first.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**検証項目（テスト関数名）**：`test_handoff_keeps_mesh_and_floor_bytes`、`test_missing_architecture_is_reported_without_gate`、`test_actual_separated_graph_does_not_reintroduce_proxy_latent`、`test_target_camera_graph_anchors_the_requested_camera`、`test_material_atlas_keeps_pixels_but_removes_original_order`、`test_teacher_context_excludes_initial_camera_and_hidden_furniture`。

**コード上の内部参照**：[worldgs/appearance_reference.py](../../worldgs/appearance_reference.py)、[worldgs/scene_policy.py](../../worldgs/scene_policy.py)、[worldgs/visible_inventory.py](../../worldgs/visible_inventory.py)、[worldgs3/conditioning.py](../../worldgs3/conditioning.py)。

## `tests/test_reference_frame_contract.py`

[ソースを開く](../../tests/test_reference_frame_contract.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**検証項目（テスト関数名）**：`test_real_image_is_not_twice_principal_point`、`test_off_center_camera_does_not_change_image_size`、`test_wrong_metadata_is_not_silently_resized`、`test_no_guess_without_actual_dimensions`、`test_failed_accessory_entry_uses_actual_image_dimensions`。

**コード上の内部参照**：[worldgs/learned_scene.py](../../worldgs/learned_scene.py)、[worldgs/reference_frame.py](../../worldgs/reference_frame.py)。

## `tests/test_relation_transport.py`

[ソースを開く](../../tests/test_relation_transport.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**検証項目（テスト関数名）**：`test_array_and_wrapper_and_fence_preserve_entire_payload`、`test_truncated_payload_does_not_salvage_first_object`、`test_ids_and_duplicates_are_not_silently_accepted`、`test_unknown_is_valid_semantics_not_failed_transport`、`test_retry_only_missing_records_and_split_bad_batches`、`test_valid_partial_record_is_retained`、`test_unrecoverable_response_does_not_get_complete_cache`、`test_current_raw_array_36_records_is_processed_without_loss`、`test_current_truncated_support_output_is_not_unknown_observation`、`test_real_payload_relations_reach_placement_specs`、`test_thick_wall_inner_face_is_measured`、`test_ceiling_contact_is_not_floor_support`、`test_mounting_moves_mesh_while_preserving_source_projection`。

**コード上の内部参照**：[worldgs/attachment_placement.py](../../worldgs/attachment_placement.py)、[worldgs/geometry.py](../../worldgs/geometry.py)、[worldgs/mesh_scene.py](../../worldgs/mesh_scene.py)、[worldgs/placement_constraints.py](../../worldgs/placement_constraints.py)、[worldgs/relation_transport.py](../../worldgs/relation_transport.py)、[worldgs/scene_relations.py](../../worldgs/scene_relations.py)。

## `tests/test_research_placement.py`

[ソースを開く](../../tests/test_research_placement.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**検証項目（テスト関数名）**：`test_bidirectional_distance_decreases_with_separation_and_detects_containment`、`test_collision_proxy_does_not_modify_open_render_mesh`、`test_topological_settling_preserves_shape_and_ground_plane`、`test_population_contains_simultaneous_global_group_updates`、`test_trial_runs_without_changing_prompt_camera_scale_or_support`、`test_complete_trial_repairs_floating_support_group_without_overlap`。

**コード上の内部参照**：[worldgs/joint_object_placement.py](../../worldgs/joint_object_placement.py)、[worldgs/mesh_interference.py](../../worldgs/mesh_interference.py)、[worldgs/research_placement.py](../../worldgs/research_placement.py)、[worldgs/rigid_interference.py](../../worldgs/rigid_interference.py)。

## `tests/test_room_enclosure.py`

[ソースを開く](../../tests/test_room_enclosure.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**検証項目（テスト関数名）**：`test_foreground_partition_cannot_be_back_wall`、`test_far_boundary_retained_with_sparse_depth_outliers`、`test_small_object_not_hidden_by_background_pixel_majority`、`test_rule_is_independent_of_scale_room_type_and_side`、`test_alternative_valid_candidate_survives`、`test_invalid_depth_does_not_supply_false_evidence`、`test_window_exterior_is_not_a_room_boundary_witness`。

**コード上の内部参照**：[worldgs/room_calibration.py](../../worldgs/room_calibration.py)、[worldgs/room_enclosure.py](../../worldgs/room_enclosure.py)。

## `tests/test_room_projection_regression.py`

[ソースを開く](../../tests/test_room_projection_regression.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**検証項目（テスト関数名）**：`test_depth_and_plane_constraints_preserve_synthetic_source_layout`。

**コード上の内部参照**：[worldgs/front_alignment.py](../../worldgs/front_alignment.py)、[worldgs/geometry.py](../../worldgs/geometry.py)、[worldgs/mesh_scene.py](../../worldgs/mesh_scene.py)、[worldgs/room_calibration.py](../../worldgs/room_calibration.py)。

## `tests/test_room_support_joint.py`

[ソースを開く](../../tests/test_room_support_joint.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**検証項目（テスト関数名）**：`test_room_dimensions_come_from_planes_not_furniture_spread`、`test_geometry_can_supply_walls_missing_from_detection_list`、`test_explicit_room_dimensions_are_retained`、`test_missing_geometry_does_not_invent_new_room`、`test_existing_support_is_reassessed_without_shape_or_camera_change`、`test_no_budget_does_not_force_support`、`test_precontact_footprint_can_defer_without_disabling_room_checks`。

**コード上の内部参照**：[worldgs/geometry.py](../../worldgs/geometry.py)、[worldgs/mesh_scene.py](../../worldgs/mesh_scene.py)、[worldgs/room_calibration.py](../../worldgs/room_calibration.py)、[worldgs/semantic_plan.py](../../worldgs/semantic_plan.py)、[worldgs/support_reassessment.py](../../worldgs/support_reassessment.py)。

## `tests/test_saved_scene_contract.py`

[ソースを開く](../../tests/test_saved_scene_contract.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**検証項目（テスト関数名）**：`test_real_model_output_inventory_to_layout`、`test_saved_metadata_cannot_hide_removed_evidence`。

**コード上の内部参照**：[worldgs/scene_contract.py](../../worldgs/scene_contract.py)、[worldgs/semantic_plan.py](../../worldgs/semantic_plan.py)、[worldgs/visible_inventory.py](../../worldgs/visible_inventory.py)。

## `tests/test_scene_contract.py`

[ソースを開く](../../tests/test_scene_contract.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**検証項目（テスト関数名）**：`test_relation_enum_rejects_unsupported_values`、`test_later_relations_are_constrained_too`、`test_value_and_quote_in_one_token`、`test_visual_aliases_share_id_and_coverage`、`test_identity_survives_cache_roundtrip`、`test_bound_image_provides_explicit_provenance_only`、`test_same_name_family_not_enough_to_merge`、`test_unknown_or_duplicate_evidence_rejected`、`test_missing_entity_stays_missing`、`test_wrong_semantic_evidence_rejected`、`test_real_failed_outlet_dimensions_pass_without_scaling`、`test_floor_furniture_minimum_unchanged`、`test_invalid_mounted_geometry_still_fails`、`test_outside_room_still_fails`、`test_logits_mask_blocks_unsupported_relation_tokens`。

**コード上の内部参照**：[worldgs/scene_contract.py](../../worldgs/scene_contract.py)、[worldgs/semantic_plan.py](../../worldgs/semantic_plan.py)、[worldgs/visible_inventory.py](../../worldgs/visible_inventory.py)。

## `tests/test_scene_mask_audit.py`

[ソースを開く](../../tests/test_scene_mask_audit.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**検証項目（テスト関数名）**：`test_reuse_audits_all_objects_without_changing_masks`、`test_visible_owner_disagreement_not_hidden_silhouette`、`test_absent_owner_is_not_silently_skipped`。

**コード上の内部参照**：[worldgs/scene_mask_audit.py](../../worldgs/scene_mask_audit.py)。

## `tests/test_scene_relations.py`

[ソースを開く](../../tests/test_scene_relations.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**検証項目（テスト関数名）**：`test_component_union_keeps_originals_and_provenance`、`test_independent_or_remote_objects_not_grouped_by_label`、`test_cycle_and_unknown_id_rejected`、`test_plausible_contact_cannot_replace_existing_floor_support`、`test_attachment_is_not_top_surface_support`、`test_joint_ownership_is_order_independent_and_preserves_coverage`、`test_projection_cannot_turn_other_object_into_positive_seed`、`test_nearby_surface_does_not_create_support_evidence`、`test_attached_children_move_with_parent_but_plausible_neighbors_do_not`、`test_unknown_or_explicit_part_is_not_absorbed`、`test_layout_guard_rejects_individual_drift_despite_global_score`、`test_conflicting_observed_parent_does_not_override_source_anchor`、`test_identical_union_replay_keeps_verified_inputs`、`test_full_mesh_audit_uses_reconstruction_units_not_archived_parts`。

**コード上の内部参照**：[worldgs/front_alignment.py](../../worldgs/front_alignment.py)、[worldgs/geometry.py](../../worldgs/geometry.py)、[worldgs/mask_handoff.py](../../worldgs/mask_handoff.py)、[worldgs/mask_ownership.py](../../worldgs/mask_ownership.py)、[worldgs/placement_constraints.py](../../worldgs/placement_constraints.py)、[worldgs/rigid_interference.py](../../worldgs/rigid_interference.py)、[worldgs/scene_relations.py](../../worldgs/scene_relations.py)、[worldgs/source_layout_guard.py](../../worldgs/source_layout_guard.py)、[worldgs/support_evidence.py](../../worldgs/support_evidence.py)、[worldgs/support_reassessment.py](../../worldgs/support_reassessment.py)。

## `tests/test_shared_surface.py`

[ソースを開く](../../tests/test_shared_surface.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**検証項目（テスト関数名）**：`test_same_world_point_has_one_color_and_surface_is_frozen`、`test_render_before_freeze_is_forbidden`、`test_initial_evidence_is_not_overwritten_by_later_views`、`test_mixed_camera_teacher_is_not_allowed`。

**コード上の内部参照**：[worldgs3/observation_integrity.py](../../worldgs3/observation_integrity.py)、[worldgs3/shared_surface.py](../../worldgs3/shared_surface.py)。

## `tests/test_silhouette_repair.py`

[ソースを開く](../../tests/test_silhouette_repair.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**検証項目（テスト関数名）**：`test_mask_repair_improves_rigid_pose_without_deformation`。

**コード上の内部参照**：[worldgs/mesh_scene.py](../../worldgs/mesh_scene.py)、[worldgs/silhouette_repair.py](../../worldgs/silhouette_repair.py)。

## `tests/test_source_silhouette_coordinates.py`

[ソースを開く](../../tests/test_source_silhouette_coordinates.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**検証項目（テスト関数名）**：`test_current_world_coordinates_override_stale_bottom_height`。

**コード上の内部参照**：[worldgs/geometry.py](../../worldgs/geometry.py)、[worldgs/mesh_scene.py](../../worldgs/mesh_scene.py)、[worldgs/silhouette_fit.py](../../worldgs/silhouette_fit.py)。

## `tests/test_support_evidence.py`

[ソースを開く](../../tests/test_support_evidence.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**検証項目（テスト関数名）**：`test_preserve_support_and_contact_as_different_fields`、`test_unknown_is_not_floor_contact`、`test_missing_evidence_cannot_certify_floor`、`test_cycle_is_recorded_as_unknown_without_forced_floor`、`test_explicit_height_and_prompt_requirements_unchanged`、`test_research_settling_does_not_snap_unknown_to_floor`、`test_unique_exact_label_maps_to_id_but_ambiguous_label_does_not`、`test_inferred_support_chain_fits_before_mesh_generation`、`test_explicit_size_prior_is_not_scaled_to_hide_conflict`、`test_interior_shelf_contact_does_not_jump_to_cabinet_top`、`test_parent_surface_search_reaches_support_from_outside_initial_radius`、`test_geometrically_unresolved_support_is_not_certified_or_floor_snapped`、`test_measured_small_component_is_not_enlarged_to_semantic_prior_minimum`、`test_measured_geometry_still_rejects_zero_negative_and_nonfinite`。

**コード上の内部参照**：[worldgs/learned_scene.py](../../worldgs/learned_scene.py)、[worldgs/placement_constraints.py](../../worldgs/placement_constraints.py)、[worldgs/research_placement.py](../../worldgs/research_placement.py)、[worldgs/semantic_plan.py](../../worldgs/semantic_plan.py)、[worldgs/support_evidence.py](../../worldgs/support_evidence.py)。

## `tests/test_support_normalization.py`

[ソースを開く](../../tests/test_support_normalization.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**検証項目（テスト関数名）**：`test_on_is_explicit_contact`、`test_conflicting_parent_rejected`、`test_unknown_target_rejected`、`test_self_support_rejected`、`test_other_relations_retained`、`test_absolute_shelf_level_is_preserved`、`test_inconsistent_relative_height_rejected`。

**コード上の内部参照**：[worldgs/semantic_plan.py](../../worldgs/semantic_plan.py)。

## `tests/test_support_packing.py`

[ソースを開く](../../tests/test_support_packing.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**検証項目（テスト関数名）**：`test_impossible_siblings_report_specific_pair`、`test_distinct_objects_fit_on_large_support`。

**コード上の内部参照**：[worldgs/layout_solver.py](../../worldgs/layout_solver.py)。

## `tests/test_unity_coordinates.py`

[ソースを開く](../../tests/test_unity_coordinates.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**検証項目（テスト関数名）**：`test_covariance_and_roundtrip`、`test_asymmetric_offcenter_projection`、`test_sh_reflection`。

**コード上の内部参照**：[worldgs/ply.py](../../worldgs/ply.py)、[worldgs3/unity_export.py](../../worldgs3/unity_export.py)。

## `tests/test_visible_inventory.py`

[ソースを開く](../../tests/test_visible_inventory.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**検証項目（テスト関数名）**：`test_unrequested_curtain_is_required_but_unconfirmed_guess_is_not`、`test_alias_and_crop_detections_do_not_inflate_bed_count`、`test_parent_furniture_does_not_suppress_nested_accessory`、`test_parts_recorded_and_curtain_is_not_architecture`、`test_shelf_level_and_wall_attachment`、`test_hierarchical_masks_can_be_selected_without_weakening_unrelated_conflicts`、`test_window_retained_as_architecture`、`test_unmodeled_window_fails_even_if_all_furniture_exists`、`test_window_requires_both_plan_and_mesh`。

**コード上の内部参照**：[worldgs/instance_assignment.py](../../worldgs/instance_assignment.py)、[worldgs/semantic_plan.py](../../worldgs/semantic_plan.py)、[worldgs/visible_inventory.py](../../worldgs/visible_inventory.py)。
