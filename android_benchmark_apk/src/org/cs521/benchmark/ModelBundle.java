package org.cs521.benchmark;
import android.content.Context;
import android.os.Build;
import java.io.*;
import java.util.*;
import org.json.*;
public final class ModelBundle {
  public final File directory,model;public final JSONObject manifest;
  private ModelBundle(File d,JSONObject m){directory=d;model=new File(d,"model.vmfb");manifest=m;}
  public static ModelBundle load(File d,String abi)throws Exception{
    File mf=new File(d,"manifest.json");if(mf.length()>65536)throw new IOException("Manifest too large");
    JSONObject m=new JSONObject(Fixtures.text(mf));
    if(m.getInt("format_version")!=1)throw new IOException("Unsupported bundle format");
    for(String key:new String[]{"name","variant","entry_point","fixture_id","runtime_revision","target_abi","cpu_target","model_sha256"})if(m.getString(key).isEmpty()||m.getString(key).length()>256)throw new IOException("Invalid "+key);
    if(!Fixtures.REVISION.equals(m.getString("runtime_revision")))throw new IOException("IREE runtime revision mismatch: expected "+Fixtures.REVISION+"; got "+m.getString("runtime_revision"));
    if(!abi.equals(m.getString("target_abi")))throw new IOException("Model targets "+m.getString("target_abi")+"; this APK runs "+abi);
    if(!"generic".equals(m.getString("cpu_target")))throw new IOException("Only generic CPU targets are supported");
    if(!"float32".equals(m.getString("input_dtype"))||!"float32".equals(m.getString("output_dtype")))throw new IOException("Only float32 interfaces are supported");
    String id=m.getString("fixture_id");if(!Fixtures.DBNET.equals(id)&&!Fixtures.ADD.equals(id))throw new IOException("Unknown fixture");
    String entry=Fixtures.ADD.equals(id)?"module.add":"module.dbnet";
    if(!entry.equals(m.getString("entry_point")))throw new IOException("Unsupported entry point");
    if(m.getInt("input_count")!=(Fixtures.ADD.equals(id)?2:1))throw new IOException("Input count mismatch");
    checkShape(m.getJSONArray("input_shape"),Fixtures.inputShape(id));checkShape(m.getJSONArray("output_shape"),Fixtures.outputShape(id));
    JSONObject settings=m.optJSONObject("compilation_settings");Object compiler=settings==null?null:settings.opt("compiler_revision");
    if(!(compiler instanceof String)||!Fixtures.REVISION.equals(compiler))throw new IOException("compiler_revision mismatch: expected "+Fixtures.REVISION+"; got "+String.valueOf(compiler));
    File model=new File(d,"model.vmfb");if(!model.isFile()||model.length()==0||model.length()>128L*1024*1024)throw new IOException("Invalid model size");
    if(!Core.sha256(model).equals(m.getString("model_sha256")))throw new IOException("Model checksum mismatch");
    return new ModelBundle(d,m);
  }
  private static void checkShape(JSONArray a,int[] shape)throws Exception{if(a.length()!=shape.length)throw new IOException("Shape mismatch");for(int i=0;i<shape.length;i++)if(a.getInt(i)!=shape[i])throw new IOException("Shape mismatch");}
  public static ModelBundle importZip(Context c,InputStream in)throws Exception{
    File dir=new File(c.getFilesDir(),"models/"+UUID.randomUUID());
    try{Core.extract(in,dir,129L*1024*1024);return load(dir,Build.SUPPORTED_ABIS[0]);}catch(Exception e){Core.delete(dir);throw e;}
  }
  public static ModelBundle smoke(Context c)throws Exception{
    File dir=new File(c.getFilesDir(),"smoke-"+Build.SUPPORTED_ABIS[0]);dir.mkdirs();
    Fixtures.asset(c,"smoke/"+Build.SUPPORTED_ABIS[0]+"/add.vmfb",new File(dir,"model.vmfb"));
    Fixtures.asset(c,"smoke/"+Build.SUPPORTED_ABIS[0]+"/manifest.json",new File(dir,"manifest.json"));
    return load(dir,Build.SUPPORTED_ABIS[0]);
  }
}
