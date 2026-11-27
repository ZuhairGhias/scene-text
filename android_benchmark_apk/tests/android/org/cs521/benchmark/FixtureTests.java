package org.cs521.benchmark;
import android.content.Context;
import java.io.*;
import java.nio.*;
import java.util.*;
import java.util.zip.*;
import org.json.*;

final class FixtureTests {
  static void check(boolean b,String message){if(!b)throw new AssertionError(message);}
  static byte[] tensor(float... v){ByteBuffer b=ByteBuffer.allocate(v.length*4).order(ByteOrder.LITTLE_ENDIAN);for(float x:v)b.putFloat(x);return b.array();}
  static byte[] archive(Context c,String mutation)throws Exception{
    JSONObject manifest=new JSONObject().put("format_version",1).put("pack_id","tests-v1").put("name","Test pack");
    JSONArray cases=new JSONArray();Map<String,byte[]> files=new LinkedHashMap<>();
    for(int i=0;i<2;i++){
      String id="case"+i;JSONArray inputs=new JSONArray(),hashes=new JSONArray();
      for(int j=0;j<3;j++){
        String name=id+"-"+j+".f32";byte[] data=j==0?tensor(1,2,3,4):j==1?tensor(10,20,30,40):tensor(11,22,33,44);
        if("nan".equals(mutation)&&i==0&&j==0)data=tensor(Float.NaN,2,3,4);
        files.put(name,data);File temp=File.createTempFile("hash","tmp",c.getCacheDir());try(FileOutputStream out=new FileOutputStream(temp)){out.write(data);}String hash=Core.sha256(temp);temp.delete();
        if(j<2){inputs.put(name);hashes.put(hash);}
        else cases.put(new JSONObject().put("id",id).put("name",id).put("contract","addition-v1").put("dtype","float32").put("input_shape",new JSONArray("[4]")).put("output_shape",new JSONArray("[4]")).put("inputs",inputs).put("input_sha256",hashes).put("reference",name).put("reference_sha256",hash).put("provenance",new JSONObject().put("source","synthetic").put("reference_model","addition").put("preprocessing","none")));
      }
    }
    if("hash".equals(mutation))cases.getJSONObject(0).put("reference_sha256",String.join("",Collections.nCopies(64,"0")));
    if("duplicate".equals(mutation))cases.getJSONObject(1).put("id","case0");
    if("shape".equals(mutation))cases.getJSONObject(0).put("input_shape",new JSONArray("[5]"));
    manifest.put("fixtures",cases);files.put("manifest.json",manifest.toString().getBytes("UTF-8"));
    if("traversal".equals(mutation))files.put("../escape",new byte[]{1});
    if("extra".equals(mutation))files.put("extra.f32",new byte[]{1});
    ByteArrayOutputStream bytes=new ByteArrayOutputStream();try(ZipOutputStream zip=new ZipOutputStream(bytes)){for(Map.Entry<String,byte[]> e:files.entrySet()){zip.putNextEntry(new ZipEntry(e.getKey()));zip.write(e.getValue());zip.closeEntry();}}return bytes.toByteArray();
  }
  static void selection(android.app.Instrumentation instrumentation,Context c)throws Exception{
    File dest=new File(c.getFilesDir(),"fixtures/selection-test");if(dest.exists())Core.delete(dest);
    FixturePack.importZip(new ByteArrayInputStream(archive(c,"")),dest);
    final Throwable[] failure={null};instrumentation.runOnMainSync(()->{try{
      FixtureSelector view=new FixtureSelector(c);view.reload();view.model("addition-v1");
      check(view.hasSelection()&&view.selection()==null,"Built-in default missing");
      android.widget.CheckBox pack=null;android.widget.Button details=null,all=null;
      for(int i=0;i<view.getChildCount();i++){android.view.View child=view.getChildAt(i);if(child instanceof android.widget.TextView){String label=((android.widget.TextView)child).getText().toString();if(label.startsWith("Test pack"))pack=(android.widget.CheckBox)child;if(label.equals("Choose individual tests"))details=(android.widget.Button)child;if(label.equals("Select all / clear all"))all=(android.widget.Button)child;}}
      check(pack!=null&&details!=null&&all!=null,"Pack controls missing");check(view.getChildCount()==4,"Individual tests not collapsed");pack.performClick();check(view.selection().length()==2,"Pack did not select all");
      ((android.widget.Button)view.getChildAt(3)).performClick();check(view.getChildCount()==6,"Details did not expand");
      ((android.widget.CheckBox)view.getChildAt(4)).performClick();check(view.selection().length()==1,"Case deselection failed");
      ((android.widget.Button)view.getChildAt(2)).performClick();check(view.selection().length()==2,"Select all failed");
      ((android.widget.Button)view.getChildAt(2)).performClick();check(!view.hasSelection(),"Clear all failed");
      view.available(false);for(int i=0;i<view.getChildCount();i++)check(!view.getChildAt(i).isEnabled(),"Active selection not locked");
      view.model("dbnet-small-v1");check(view.getChildCount()==1,"Incompatible pack shown");
      view.measure(android.view.View.MeasureSpec.makeMeasureSpec(240,android.view.View.MeasureSpec.EXACTLY),android.view.View.MeasureSpec.makeMeasureSpec(0,android.view.View.MeasureSpec.UNSPECIFIED));check(view.getMeasuredWidth()==240,"Width not constrained");
    }catch(Throwable e){failure[0]=e;}});Core.delete(dest);if(failure[0]!=null)throw new AssertionError("Selection UI",failure[0]);
  }
  static FixturePack run(Context c)throws Exception{
    File root=new File(c.getCacheDir(),"fixture-tests-"+UUID.randomUUID());root.mkdirs();
    for(String bad:new String[]{"hash","duplicate","shape","nan","traversal","extra"}){
      File dir=new File(root,bad);try{FixturePack.importZip(new ByteArrayInputStream(archive(c,bad)),dir);throw new AssertionError("Accepted "+bad);}catch(IOException expected){}
      check(!dir.exists(),"Partial import retained");
    }
    FixturePack p=FixturePack.importZip(new ByteArrayInputStream(archive(c,"")),new File(root,"valid"));
    check(p.cases.size()==2,"Missing cases");check(p.cases.get(0).inputs()[0][1]==2,"Tensor changed");
    check(p.cases.get(0).reference()[3]==44,"Reference changed");
    check(p.cases.get(0).compatible("addition-v1"),"Compatible fixture rejected");
    check(!p.cases.get(0).compatible("dbnet-small-v1"),"Incompatible fixture accepted");return p;
  }
}
