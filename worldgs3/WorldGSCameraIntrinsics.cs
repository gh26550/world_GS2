using UnityEngine;
[ExecuteAlways, RequireComponent(typeof(Camera))]
public class WorldGSCameraIntrinsics : MonoBehaviour {
 public int width,height; public float[] intrinsics;
 void OnEnable(){Apply();} void OnValidate(){Apply();}
 void OnPreCull(){Apply();}
 public void Apply(){
  if(width<=0||height<=0||intrinsics==null||intrinsics.Length!=4)return;
  var cam=GetComponent<Camera>();var k=intrinsics;float n=cam.nearClipPlane,f=cam.farClipPlane;
  cam.aspect=(float)width/height;
  Matrix4x4 m=Matrix4x4.zero;
  m[0,0]=2*k[0]/width;m[1,1]=2*k[1]/height;
  m[0,2]=1-2*k[2]/width;m[1,2]=2*k[3]/height-1;
  m[2,2]=-(f+n)/(f-n);m[2,3]=-2*f*n/(f-n);m[3,2]=-1;
  cam.projectionMatrix=m;
 }
}
