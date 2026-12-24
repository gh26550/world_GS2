# 回帰テストと入力例

[全体説明へ戻る](../program_files_ja.md)

## `tests/fixtures/relation_array_36.json`

[ソースを開く](../../tests/fixtures/relation_array_36.json)

36物体の関係推論が配列で返った実例のテスト入力。全件を読めることの回帰確認に使う。

## `tests/fixtures/scene_contract/office_grounding.json`

[ソースを開く](../../tests/fixtures/scene_contract/office_grounding.json)

画像証拠IDと検出領域の対応を検証するオフィス例のテスト入力。

## `tests/fixtures/scene_contract/office_plan.json`

[ソースを開く](../../tests/fixtures/scene_contract/office_plan.json)

画像証拠と配置計画の対応を検証するオフィス例のテスト入力。

## `tests/fixtures/support_response_truncated.txt`

[ソースを開く](../../tests/fixtures/support_response_truncated.txt)

途中で途切れた支持推論応答のテスト入力。通信・解析失敗をunknown扱いで通さないことを確認する。

## `tests/test_active_repair.py`

[ソースを開く](../../tests/test_active_repair.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**主要な定義**：`ActiveRepairTest`。

**検証項目**：`test_local_repair_preserves_disconnected_thin_part`、`test_empty_candidate_cannot_remove_object`、`test_no_conflict_no_edit`、`test_no_sacrifice_other_object`、`test_effective_mask_requires_provenance_and_keeps_original`。

## `tests/test_alignment_solver.py`

[ソースを開く](../../tests/test_alignment_solver.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**主要な定義**：`AlignmentSolverTest`。

**検証項目**：`test_complete_checkpoint_reuses_identical_solution`、`test_budget_stops_without_quality_pass_and_resumes`、`test_different_signature_does_not_reuse_saved_scene`、`test_shared_scale_and_original_relations_are_not_independent`、`test_robust_cost_matches_scipy_soft_l1_definition`。

## `tests/test_appearance_policy.py`

[ソースを開く](../../tests/test_appearance_policy.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**主要な定義**：`AppearancePolicyTest`、`SurfaceSamplingTest`。

**検証項目**：`test_real_black_is_supervised_and_invalid_geometry_is_not`、`test_invalid_pixels_do_not_dilute_loss`、`test_no_hidden_reference_or_teacher_bias`、`test_fixed_geometry_digest_detects_change`、`test_mesh_is_preserved_and_budget_is_explicit`、`test_zero_budget_uses_surface_density`。

## `tests/test_architecture_contract.py`

[ソースを開く](../../tests/test_architecture_contract.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**主要な定義**：`ArchitectureContractTest`。

**検証項目**：`test_ledger_without_geometry_is_not_enough`、`test_recovery_changes_only_missing_architecture`、`test_existing_geometry_does_not_get_regenerated`、`test_invalid_repair_is_rejected_without_clipping`、`test_no_window_requirement_adds_no_window`、`test_unsupported_representation_stays_a_failure`、`test_confirmed_image_window_requires_geometry`。

## `tests/test_camera_shortfall.py`

[ソースを開く](../../tests/test_camera_shortfall.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**主要な定義**：`frame`、`CameraShortfallTest`。

**検証項目**：`test_dense_partial_is_explicit_and_strict_remains_default`、`test_context_shortage_still_reaches_expansion`。

## `tests/test_coherent_reference.py`

[ソースを開く](../../tests/test_coherent_reference.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**主要な定義**：`CoherentReferenceTest`。

**検証項目**：`test_plane_material_is_continuous_and_robust_to_wrong_pixel`、`test_floor_material_is_a_world_coordinate_function`、`test_texels_stay_on_original_triangle_without_geometry_change`。

## `tests/test_contact_footprint.py`

[ソースを開く](../../tests/test_contact_footprint.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**主要な定義**：`ContactFootprintTest`。

**検証項目**：`test_overhanging_shade_is_not_the_contact_base`、`test_actual_unsupported_base_still_fails`、`test_local_placement_repairs_edge_overhang`、`test_projected_mask_loss_detects_small_displacement`。

## `tests/test_detection_backend_path.py`

[ソースを開く](../../tests/test_detection_backend_path.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**主要な定義**：`DetectionBackendPathTest`。

**検証項目**：`test_request_uses_configured_backend`、`test_default_points_to_this_project`。

## `tests/test_entity_inventory.py`

[ソースを開く](../../tests/test_entity_inventory.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**主要な定義**：`row`、`EntityInventoryTest`。

**検証項目**：`test_alias_plural`、`test_floor_material_context`、`test_entities_and_parts`、`test_hallucinated_attributes`、`test_partial_mask_bbox_dedup_is_symmetric`、`test_disjoint_masks_survive_overlapping_boxes`、`test_parent_mask_ownership`、`test_parented_pot_and_standalone_pot`、`test_noisy_count_does_not_become_verified_requirement`、`test_legacy_verified_counts_remain_required`。

## `tests/test_entrypoint_cleanup.py`

[ソースを開く](../../tests/test_entrypoint_cleanup.py)

整理前の原本との処理本体比較、引数・環境の同一性、標準呼出順、統一入口とWindowsからの受渡しを検証する。

**主要な定義**：`definition`、`WithoutImports`、`EntrypointCleanupTest`。

**検証項目**：`test_shared_helpers_are_exact_copies`、`test_mesh_and_gs_algorithms_unchanged_except_import_locations`、`test_default_launcher_arguments_and_environment_unchanged`、`test_orchestrator_prepares_then_launches_same_shared_generation`、`test_generation_implementation_has_no_changed_body`、`test_single_top_level_execution_entry`、`test_windows_uses_same_entrypoint_and_configured_linux_root`、`test_unified_dispatch_for_generation_and_maintenance`。

## `tests/test_evaluation_recovery.py`

[ソースを開く](../../tests/test_evaluation_recovery.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**主要な定義**：`RecoveryTest`。

**検証項目**：`test_copy_preserves_binary_inputs_and_rebases_metadata_only`。

## `tests/test_evidence_specificity.py`

[ソースを開く](../../tests/test_evidence_specificity.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**主要な定義**：`EvidenceSpecificityTest`。

**検証項目**：`test_specific_observation_retained`、`test_unrelated_identity_still_rejected`、`test_no_broadening_part_to_whole`。

## `tests/test_generality_evaluation.py`

[ソースを開く](../../tests/test_generality_evaluation.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**主要な定義**：`GeneralityEvaluationTest`。

**検証項目**：`test_config_mutation_invalidates_fingerprint`、`test_static_templates_are_included_in_freeze_manifest`、`test_camera_identity_checks_intrinsics_as_well_as_pose`、`test_progress_reports_scaffold_failure_not_starting`。

## `tests/test_hotel_v2.py`

[ソースを開く](../../tests/test_hotel_v2.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**主要な定義**：`HotelV2Test`、`SurfaceExclusionTest`、`ProjectionDemandTest`。

**検証項目**：`test_budget_and_mesh_anchors`、`test_budget_cannot_drop_components`、`test_only_observed_texels_are_painted`、`test_joint_motion_is_uniform_and_source_nonregression`、`test_floor_never_inherits_observed_object_or_window_pixels`、`test_wall_does_not_exclude_itself_but_excludes_objects`、`test_error_increases_density_demand_without_dropping_unseen_faces`、`test_zero_error_is_finite_uniform_demand`。

## `tests/test_image_openings.py`

[ソースを開く](../../tests/test_image_openings.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**主要な定義**：`ImageOpeningTest`。

**検証項目**：`test_back_wall_from_image_rays`、`test_side_wall_selected_instead_of_fixed_back_wall`、`test_ceiling_view_does_not_invent_window_wall`。

## `tests/test_image_plan_stage.py`

[ソースを開く](../../tests/test_image_plan_stage.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**主要な定義**：`ImagePlanStageTest`。

**検証項目**：`test_overlap_does_not_reject_unfitted_image_prior`、`test_bad_numbers_still_rejected`、`test_duplicate_ids_still_rejected`、`test_postfit_and_nonimage_checks_remain_strict`。

## `tests/test_immutable_resume.py`

[ソースを開く](../../tests/test_immutable_resume.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**主要な定義**：`ImmutableResumeTest`。

**検証項目**：`test_resume_independent_of_mutable_workspace`、`test_modified_mesh_is_never_reused`、`test_changed_request_rejected`、`test_downstream_geometry_must_agree`。

## `tests/test_instance_assignment.py`

[ソースを開く](../../tests/test_instance_assignment.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**主要な定義**：`InstanceAssignmentTest`。

**検証項目**：`test_selects_alternative_instead_of_posthoc_conflict_failure`、`test_real_conflict_still_rejected`、`test_quality_gate_not_relaxed`。

## `tests/test_layout_observability.py`

[ソースを開く](../../tests/test_layout_observability.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**主要な定義**：`ObservabilityTest`、`PriorOnlyFitTest`、`PartialImageEvidenceTest`。

**検証項目**：`test_one_side_cannot_define_room_width`、`test_opposing_sides_enable_width_but_not_hidden_height`、`test_no_walls_retains_priors_without_free_camera_rotation`、`test_less_evidence_never_widens_unknown_axis_search`、`test_source_layout_is_fit_without_expanding_unobserved_room`、`test_one_visible_wall_sets_camera_offset_not_an_extra_room_width`、`test_missing_floor_uses_prior_only_instead_of_free_joint_expansion`。

## `tests/test_mask_handoff.py`

[ソースを開く](../../tests/test_mask_handoff.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**主要な定義**：`MaskHandoffTest`、`HandoffFollowupTest`、`DepthHandoffTest`。

**検証項目**：`test_lossless_handoff_including_thin_features`、`test_segment_worker_never_loads_model_for_original_masks`、`test_changed_image_is_rejected`、`test_changed_mask_is_rejected`、`test_missing_original_does_not_fall_back_to_box`、`test_old_comparison_masks_are_not_upsampled`、`test_duplicate_detection_id_rejected`、`test_signature_tracks_inputs_and_seed`、`test_full_mask_tampering_fails_alignment`、`test_outer_cache_rejects_changed_inputs`、`test_signature_tracks_original_image_and_mask`、`test_architecture_masks_reused_without_loading_model`、`test_same_source_reuses_depth_and_pointmap`、`test_changed_model_invalidates_depth`。

## `tests/test_mask_repair_cache.py`

[ソースを開く](../../tests/test_mask_repair_cache.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**主要な定義**：`MaskRepairCacheTest`。

**検証項目**：`test_exact_completed_stage_is_reused_and_projection_requires_new_stage`、`test_changed_mask_cannot_reuse_cached_output`、`test_legacy_reuse_requires_all_exact_reconstruction_signatures`。

## `tests/test_mesh_interference.py`

[ソースを開く](../../tests/test_mesh_interference.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**主要な定義**：`MeshInterferenceTest`、`SourcePreservationTest`、`JointPlacementTest`。

**検証項目**：`test_support_contact_and_other_intersection_are_distinct`、`test_support_group_search_works_with_nonfloor_child`、`test_unresolved_is_recorded_without_forced_change`、`test_inspection_runs_without_silhouette_flag`、`test_aabb_overlap_without_mesh_contact_is_not_candidate`、`test_joint_progress_preserves_aggregate_source_silhouette`、`test_both_objects_must_move_in_narrow_room`、`test_connected_chain_includes_all_three_objects`。

## `tests/test_multicontact_grounding.py`

[ソースを開く](../../tests/test_multicontact_grounding.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**主要な定義**：`table`、`MultiContactGroundingTest`。

**検証項目**：`test_tilted_four_supports_level_without_mesh_warp`、`test_same_source_transform_preserves_relative_metric`、`test_gravity_is_applied_in_camera_frame_before_view_yaw`、`test_non_coplanar_bottoms_are_not_forced_to_pass`、`test_continuous_flat_base_supported`、`test_unknown_attachment_not_dragged_with_support_hypothesis`、`test_layout_guard_rejects_source_position_shift`。

## `tests/test_observation_rebase.py`

[ソースを開く](../../tests/test_observation_rebase.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**主要な定義**：`CommonFrameTest`、`OpeningContractTest`、`LegacyApertureTest`、`BoundaryEvidenceTest`。

**検証項目**：`test_shrink_unobserved_extents_preserves_projection_and_object_relations`、`test_absent_walls_use_prior_without_moving_objects_relative_to_camera`、`test_metric_object_dimensions_are_not_rescaled`、`test_expansion_only_when_geometry_cannot_fit_prior_is_reported`、`test_ceiling_attachment_is_preserved_when_no_ceiling_plane_is_detected`、`test_source_opening_on_side_wall_does_not_require_invented_back_window`、`test_source_opening_outside_room_remains_invalid`、`test_legacy_opening_clearance_is_kept_without_clipping_window`、`test_legacy_aperture_minimums_are_not_broken_by_unit_conversion`、`test_right_only_wall_uses_mirrored_common_frame`、`test_two_observed_side_walls_are_not_cropped_to_prior`、`test_explicit_inactive_calibration_keeps_room_and_furniture`。

## `tests/test_placement_constraints.py`

[ソースを開く](../../tests/test_placement_constraints.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**主要な定義**：`PlacementConstraintTest`。

**検証項目**：`test_parent_contact_survives_parent_dimension_update`、`test_ceiling_contact_survives_own_dimension_update`、`test_no_reanchoring_to_make_unknown_height_fit`、`test_prompt_numeric_is_not_overridden`、`test_unverified_fixed_height_is_rejected`、`test_support_levels_are_recomputed_not_reshaped`、`test_optimization_overrides_do_not_mutate_input`、`test_floor_contact_unchanged_for_arbitrary_names`。

## `tests/test_planner_output.py`

[ソースを開く](../../tests/test_planner_output.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**主要な定義**：`PlannerOutputTest`。

**検証項目**：`test_string_braces_are_not_end`、`test_closed_fenced_json`、`test_truncation_is_not_repaired`、`test_invalid_control_character_still_fails`。

## `tests/test_prompt_authority.py`

[ソースを開く](../../tests/test_prompt_authority.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**主要な定義**：`PromptAuthorityTest`、`InitialPromptHandoffTest`。

**検証項目**：`test_original_prompt_is_not_augmented`、`test_inferred_relation_is_not_a_mandatory_condition`、`test_exact_quote_can_authorize_a_relation`、`test_fabricated_or_irrelevant_quote_is_not_enough`、`test_injection_of_a_new_requirement_is_rejected`、`test_string_and_dictionary_existing_ids_are_not_missing`、`test_real_prompt_discrepancy_is_visible_not_claimed_pass`、`test_evidence_does_not_become_a_requirement`、`test_original_prompt_cannot_change_after_capture`、`test_production_front_generation_receives_exact_original_prompt`。

## `tests/test_provisional_support_bounds.py`

[ソースを開く](../../tests/test_provisional_support_bounds.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**主要な定義**：`ProvisionalSupportBoundsTest`。

**検証項目**：`test_only_supported_provisional_bounds_are_deferred`、`test_root_outside_still_rejected`、`test_invalid_child_geometry_still_rejected`。

## `tests/test_reference_first.py`

[ソースを開く](../../tests/test_reference_first.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**主要な定義**：`ReferenceFirstTest`。

**検証項目**：`test_handoff_keeps_mesh_and_floor_bytes`、`test_missing_architecture_is_reported_without_gate`、`test_actual_separated_graph_does_not_reintroduce_proxy_latent`、`test_target_camera_graph_anchors_the_requested_camera`、`test_material_atlas_keeps_pixels_but_removes_original_order`、`test_teacher_context_excludes_initial_camera_and_hidden_furniture`。

## `tests/test_reference_frame_contract.py`

[ソースを開く](../../tests/test_reference_frame_contract.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**主要な定義**：`ReferenceFrameContractTest`。

**検証項目**：`test_real_image_is_not_twice_principal_point`、`test_off_center_camera_does_not_change_image_size`、`test_wrong_metadata_is_not_silently_resized`、`test_no_guess_without_actual_dimensions`、`test_failed_accessory_entry_uses_actual_image_dimensions`。

## `tests/test_relation_transport.py`

[ソースを開く](../../tests/test_relation_transport.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**主要な定義**：`row`、`RelationTransportTest`、`AttachmentGeometryTest`。

**検証項目**：`test_array_and_wrapper_and_fence_preserve_entire_payload`、`test_truncated_payload_does_not_salvage_first_object`、`test_ids_and_duplicates_are_not_silently_accepted`、`test_unknown_is_valid_semantics_not_failed_transport`、`test_retry_only_missing_records_and_split_bad_batches`、`test_valid_partial_record_is_retained`、`test_unrecoverable_response_does_not_get_complete_cache`、`test_current_raw_array_36_records_is_processed_without_loss`、`test_current_truncated_support_output_is_not_unknown_observation`、`test_real_payload_relations_reach_placement_specs`、`test_thick_wall_inner_face_is_measured`、`test_ceiling_contact_is_not_floor_support`、`test_mounting_moves_mesh_while_preserving_source_projection`。

## `tests/test_research_placement.py`

[ソースを開く](../../tests/test_research_placement.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**主要な定義**：`ResearchPlacementTest`。

**検証項目**：`test_bidirectional_distance_decreases_with_separation_and_detects_containment`、`test_collision_proxy_does_not_modify_open_render_mesh`、`test_topological_settling_preserves_shape_and_ground_plane`、`test_population_contains_simultaneous_global_group_updates`、`test_trial_runs_without_changing_prompt_camera_scale_or_support`、`test_complete_trial_repairs_floating_support_group_without_overlap`。

## `tests/test_room_enclosure.py`

[ソースを開く](../../tests/test_room_enclosure.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**主要な定義**：`RoomEnclosureTest`、`OpeningEvidenceTest`。

**検証項目**：`test_foreground_partition_cannot_be_back_wall`、`test_far_boundary_retained_with_sparse_depth_outliers`、`test_small_object_not_hidden_by_background_pixel_majority`、`test_rule_is_independent_of_scale_room_type_and_side`、`test_alternative_valid_candidate_survives`、`test_invalid_depth_does_not_supply_false_evidence`、`test_window_exterior_is_not_a_room_boundary_witness`。

## `tests/test_room_projection_regression.py`

[ソースを開く](../../tests/test_room_projection_regression.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**主要な定義**：`RoomProjectionRegressionTest`。

**検証項目**：`test_depth_and_plane_constraints_preserve_synthetic_source_layout`。

## `tests/test_room_support_joint.py`

[ソースを開く](../../tests/test_room_support_joint.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**主要な定義**：`RoomCalibrationTest`、`SupportReassessmentTest`、`PlacementStageTest`。

**検証項目**：`test_room_dimensions_come_from_planes_not_furniture_spread`、`test_geometry_can_supply_walls_missing_from_detection_list`、`test_explicit_room_dimensions_are_retained`、`test_missing_geometry_does_not_invent_new_room`、`test_existing_support_is_reassessed_without_shape_or_camera_change`、`test_no_budget_does_not_force_support`、`test_precontact_footprint_can_defer_without_disabling_room_checks`。

## `tests/test_saved_scene_contract.py`

[ソースを開く](../../tests/test_saved_scene_contract.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**主要な定義**：`SavedSceneContractTest`。

**検証項目**：`test_real_model_output_inventory_to_layout`、`test_saved_metadata_cannot_hide_removed_evidence`。

## `tests/test_scene_contract.py`

[ソースを開く](../../tests/test_scene_contract.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**主要な定義**：`SceneContractTest`、`MountedFixtureTest`、`RelationDecodingTest`。

**検証項目**：`test_relation_enum_rejects_unsupported_values`、`test_later_relations_are_constrained_too`、`test_value_and_quote_in_one_token`、`test_visual_aliases_share_id_and_coverage`、`test_identity_survives_cache_roundtrip`、`test_bound_image_provides_explicit_provenance_only`、`test_same_name_family_not_enough_to_merge`、`test_unknown_or_duplicate_evidence_rejected`、`test_missing_entity_stays_missing`、`test_wrong_semantic_evidence_rejected`、`test_real_failed_outlet_dimensions_pass_without_scaling`、`test_floor_furniture_minimum_unchanged`、`test_invalid_mounted_geometry_still_fails`、`test_outside_room_still_fails`、`test_logits_mask_blocks_unsupported_relation_tokens`。

## `tests/test_scene_mask_audit.py`

[ソースを開く](../../tests/test_scene_mask_audit.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**主要な定義**：`SceneMaskAuditTest`。

**検証項目**：`test_reuse_audits_all_objects_without_changing_masks`、`test_visible_owner_disagreement_not_hidden_silhouette`、`test_absent_owner_is_not_silently_skipped`。

## `tests/test_scene_relations.py`

[ソースを開く](../../tests/test_scene_relations.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**主要な定義**：`SceneRelationsTest`。

**検証項目**：`test_component_union_keeps_originals_and_provenance`、`test_independent_or_remote_objects_not_grouped_by_label`、`test_cycle_and_unknown_id_rejected`、`test_plausible_contact_cannot_replace_existing_floor_support`、`test_attachment_is_not_top_surface_support`、`test_joint_ownership_is_order_independent_and_preserves_coverage`、`test_projection_cannot_turn_other_object_into_positive_seed`、`test_nearby_surface_does_not_create_support_evidence`、`test_attached_children_move_with_parent_but_plausible_neighbors_do_not`、`test_unknown_or_explicit_part_is_not_absorbed`、`test_layout_guard_rejects_individual_drift_despite_global_score`、`test_conflicting_observed_parent_does_not_override_source_anchor`、`test_identical_union_replay_keeps_verified_inputs`、`test_full_mesh_audit_uses_reconstruction_units_not_archived_parts`。

## `tests/test_shared_surface.py`

[ソースを開く](../../tests/test_shared_surface.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**主要な定義**：`SharedSurfaceTest`。

**検証項目**：`test_same_world_point_has_one_color_and_surface_is_frozen`、`test_render_before_freeze_is_forbidden`、`test_initial_evidence_is_not_overwritten_by_later_views`、`test_mixed_camera_teacher_is_not_allowed`。

## `tests/test_silhouette_repair.py`

[ソースを開く](../../tests/test_silhouette_repair.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**主要な定義**：`VisiblePoseTest`。

**検証項目**：`test_mask_repair_improves_rigid_pose_without_deformation`。

## `tests/test_source_silhouette_coordinates.py`

[ソースを開く](../../tests/test_source_silhouette_coordinates.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**主要な定義**：`SilhouetteCoordinateTest`。

**検証項目**：`test_current_world_coordinates_override_stale_bottom_height`。

## `tests/test_support_evidence.py`

[ソースを開く](../../tests/test_support_evidence.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**主要な定義**：`SupportEvidenceTest`。

**検証項目**：`test_preserve_support_and_contact_as_different_fields`、`test_unknown_is_not_floor_contact`、`test_missing_evidence_cannot_certify_floor`、`test_cycle_is_recorded_as_unknown_without_forced_floor`、`test_explicit_height_and_prompt_requirements_unchanged`、`test_research_settling_does_not_snap_unknown_to_floor`、`test_unique_exact_label_maps_to_id_but_ambiguous_label_does_not`、`test_inferred_support_chain_fits_before_mesh_generation`、`test_explicit_size_prior_is_not_scaled_to_hide_conflict`、`test_interior_shelf_contact_does_not_jump_to_cabinet_top`、`test_parent_surface_search_reaches_support_from_outside_initial_radius`、`test_geometrically_unresolved_support_is_not_certified_or_floor_snapped`、`test_measured_small_component_is_not_enlarged_to_semantic_prior_minimum`、`test_measured_geometry_still_rejects_zero_negative_and_nonfinite`。

## `tests/test_support_normalization.py`

[ソースを開く](../../tests/test_support_normalization.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**主要な定義**：`SupportNormalizationTest`、`SupportHeightTest`。

**検証項目**：`test_on_is_explicit_contact`、`test_conflicting_parent_rejected`、`test_unknown_target_rejected`、`test_self_support_rejected`、`test_other_relations_retained`、`test_absolute_shelf_level_is_preserved`、`test_inconsistent_relative_height_rejected`。

## `tests/test_support_packing.py`

[ソースを開く](../../tests/test_support_packing.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**主要な定義**：`SupportPackingTest`。

**検証項目**：`test_impossible_siblings_report_specific_pair`、`test_distinct_objects_fit_on_large_support`。

## `tests/test_unity_coordinates.py`

[ソースを開く](../../tests/test_unity_coordinates.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**主要な定義**：`UnityCoordinatesTest`。

**検証項目**：`test_covariance_and_roundtrip`、`test_asymmetric_offcenter_projection`、`test_sh_reflection`。

## `tests/test_visible_inventory.py`

[ソースを開く](../../tests/test_visible_inventory.py)

回帰テスト。次のテスト名に示す入力契約・幾何処理・保存結果を検証する。モデル本生成の視覚品質を保証するものではない。

**主要な定義**：`VisibleInventoryTest`、`CompletenessAuditTest`。

**検証項目**：`test_unrequested_curtain_is_required_but_unconfirmed_guess_is_not`、`test_alias_and_crop_detections_do_not_inflate_bed_count`、`test_parent_furniture_does_not_suppress_nested_accessory`、`test_parts_recorded_and_curtain_is_not_architecture`、`test_shelf_level_and_wall_attachment`、`test_hierarchical_masks_can_be_selected_without_weakening_unrelated_conflicts`、`test_window_retained_as_architecture`、`test_unmodeled_window_fails_even_if_all_furniture_exists`、`test_window_requires_both_plan_and_mesh`。

## `tests/test_evidence_binding_repair.py`

[ソースを開く](../../tests/test_evidence_binding_repair.py)

IDだけの修正、物体数と配置の保持、不明ID・重複・余分な形状指定の拒否、失敗時の無変更を確認する8件の回帰テスト。

## `tests/test_reconstruction_preflight.py`

[ソースを開く](../../tests/test_reconstruction_preflight.py)

退化マスク、重複、支持・明示制約、原マスク保持、既存キャッシュ、再開、共有資産経路の13件の回帰テスト。

## `tests/test_small_source_alignment.py`

[ソースを開く](../../tests/test_small_source_alignment.py)

少数画素を位置観測として保持する処理、退化マスク拒否、形状事前値の保持、疎行列整合、実際の共同配置の7件の回帰テスト。
