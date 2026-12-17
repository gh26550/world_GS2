using System;
using UnityEngine;

// Exported world-space poses; do not parent to the splat renderer.
public class WorldGSCameraImport : MonoBehaviour {
    public TextAsset cameraJson;
    [Serializable] public class Entry { public string id; public float[] position; public float[] rotation_xyzw; public float[] intrinsics; }
    [Serializable] public class Bundle { public string coordinate_system; public int width,height; public Entry[] cameras; }
    [ContextMenu("Import cameras")]
    public void ImportCameras() {
        if (!cameraJson) throw new Exception("Assign cameras_unity.json first");
        var data=JsonUtility.FromJson<Bundle>(cameraJson.text);
        if(data.coordinate_system!="unity_y_up_v1") throw new Exception("Unsupported coordinate contract");
        var holder=new GameObject("WorldGS cameras (Unity Y-up)");
        foreach(var entry in data.cameras) {
            var go=new GameObject(entry.id); go.transform.SetParent(holder.transform,false);
            var p=entry.position; var q=entry.rotation_xyzw;
            go.transform.SetPositionAndRotation(new Vector3(p[0],p[1],p[2]),new Quaternion(q[0],q[1],q[2],q[3]));
            var cam=go.AddComponent<Camera>();cam.enabled=false;cam.nearClipPlane=.01f;cam.farClipPlane=1000f;
            cam.aspect=(float)data.width/data.height;
            var settings=go.AddComponent<WorldGSCameraIntrinsics>();
            settings.width=data.width;settings.height=data.height;settings.intrinsics=entry.intrinsics;settings.Apply();
        }
    }
}
