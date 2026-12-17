# Unity import (unity_y_up_v1)
1. Re-create the Gaussian asset from scene_unity.ply (do not reuse the old imported asset).
2. Place the renderer at Position (0,0,0), Rotation (0,0,0), Scale (1,1,1), with no transformed parents. Remove previous axis correction rotations or negative scales.
3. Copy WorldGSCameraImport.cs, WorldGSCameraIntrinsics.cs and cameras_unity.json into Unity Assets. Attach the script to a separate empty GameObject, assign the JSON TextAsset, then use its Import cameras context menu. Cameras are created disabled at world poses; enable exactly one to compare the corresponding HTML image.
4. Keep the renderer SH degree setting consistent with the source. This export transforms SH1-3 as well as Gaussian covariance.
5. scene.ply, scene_mesh.glb, dataset.json and training arrays retain INTERNAL coordinates. Do not mix scene_mesh.glb with Unity-export cameras without the same world conversion. camera_review.html uses the Unity export coordinate contract; its oblique map screen-right is not camera-image-right.
6. This conversion requires no new teachers or GS retraining. Generated PNGs are not flipped. Unity runtime visual verification remains a separate check.
