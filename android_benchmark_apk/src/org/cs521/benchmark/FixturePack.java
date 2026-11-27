package org.cs521.benchmark;
import java.io.*;
import java.nio.*;
import java.util.*;
import java.util.zip.*;
import org.json.*;

/** Immutable imported cases. Contract IDs describe model semantics, not individual inputs. */
public final class FixturePack {
  private static final long MAX_BYTES=128L*1024*1024;
  public final File directory;
  public final String id,name;
  public final List<Case> cases;
  private FixturePack(File d,String i,String n,List<Case> c){directory=d;id=i;name=n;cases=Collections.unmodifiableList(c);}
  private static String text(JSONObject o,String key)throws Exception{
    Object v=o.get(key);if(!(v instanceof String)||((String)v).trim().isEmpty()||((String)v).length()>256)throw new IOException("Invalid "+key);return (String)v;
  }
  private static String identity(JSONObject o,String key)throws Exception{String s=text(o,key);if(!s.matches("[A-Za-z0-9][A-Za-z0-9_.-]{0,63}"))throw new IOException("Invalid "+key);return s;}
  public static final class Case {
    public final String id,name,contract,packId;
    public final File directory;
    public final JSONObject metadata;
    private Case(File d,String pack,JSONObject m)throws Exception{directory=d;packId=pack;metadata=m;id=identity(m,"id");name=text(m,"name");contract=text(m,"contract");}
    public boolean compatible(String modelContract){return contract.equals(modelContract);}
    public float[][] inputs()throws Exception{
      JSONArray names=metadata.getJSONArray("inputs"),hashes=metadata.getJSONArray("input_sha256");float[][] result=new float[names.length()][];
      for(int i=0;i<result.length;i++)result[i]=tensor(directory,names.getString(i),hashes.getString(i),Fixtures.ADD.equals(contract)?4:184320);
      return result;
    }
    public float[] reference()throws Exception{return tensor(directory,metadata.getString("reference"),metadata.getString("reference_sha256"),Fixtures.ADD.equals(contract)?4:61440);}
  }
  private static float[] tensor(File dir,String name,String hash,int count)throws Exception{
    if(!name.matches("[A-Za-z0-9][A-Za-z0-9_.-]{0,79}\\.f32"))throw new IOException("Invalid tensor filename");
    File f=new File(dir,name);if(!f.isFile()||f.length()!=count*4L)throw new IOException("Fixture tensor size mismatch");
    if(!hash.matches("[a-f0-9]{64}")||!Core.sha256(f).equals(hash))throw new IOException("Fixture tensor checksum mismatch");
    byte[] bytes=new byte[count*4];try(DataInputStream in=new DataInputStream(new FileInputStream(f))){in.readFully(bytes);}
    float[] values=new float[count];ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(values);
    for(float v:values)if(!Float.isFinite(v))throw new IOException("Nonfinite fixture tensor");return values;
  }
  public static FixturePack load(File dir)throws IOException{
    try{
      File mf=new File(dir,"manifest.json");if(!mf.isFile()||mf.length()>65536)throw new IOException("Invalid fixture manifest");
      JSONObject m=new JSONObject(Fixtures.text(mf));if(m.getInt("format_version")!=1)throw new IOException("Unsupported fixture pack format");
      String id=identity(m,"pack_id"),name=text(m,"name");JSONArray rows=m.getJSONArray("fixtures");
      if(rows.length()<1||rows.length()>64)throw new IOException("Pack must contain 1 to 64 cases");
      List<Case> cases=new ArrayList<>();Set<String> ids=new HashSet<>(),expected=new HashSet<>();expected.add("manifest.json");
      for(int i=0;i<rows.length();i++){
        Case c=new Case(dir,id,rows.getJSONObject(i));JSONObject r=c.metadata;
        if(!ids.add(c.id))throw new IOException("Duplicate fixture ID");
        if(!Fixtures.ADD.equals(c.contract)&&!Fixtures.DBNET.equals(c.contract))throw new IOException("Unknown fixture contract");
        if(!"float32".equals(text(r,"dtype")))throw new IOException("Unsupported fixture dtype");
        shape(r.getJSONArray("input_shape"),Fixtures.inputShape(c.contract));shape(r.getJSONArray("output_shape"),Fixtures.outputShape(c.contract));
        JSONObject p=r.getJSONObject("provenance");for(String k:new String[]{"source","reference_model","preprocessing"})text(p,k);
        JSONArray inputs=r.getJSONArray("inputs"),hashes=r.getJSONArray("input_sha256");int count=Fixtures.ADD.equals(c.contract)?2:1;
        if(inputs.length()!=count||hashes.length()!=count)throw new IOException("Fixture input count mismatch");
        for(int j=0;j<count;j++)if(!expected.add(inputs.getString(j)))throw new IOException("Duplicate tensor filename");
        if(!expected.add(r.getString("reference")))throw new IOException("Duplicate tensor filename");
        c.inputs();c.reference();cases.add(c);
      }
      String[] actual=dir.list();if(actual==null||!expected.equals(new HashSet<>(Arrays.asList(actual))))throw new IOException("Unexpected or missing fixture files");
      return new FixturePack(dir,id,name,cases);
    }catch(IOException e){throw e;}catch(Exception e){throw new IOException("Invalid fixture pack: "+e.getMessage(),e);}
  }
  private static void shape(JSONArray values,int[] expected)throws Exception{
    if(values.length()!=expected.length)throw new IOException("Fixture shape mismatch");
    for(int i=0;i<expected.length;i++)if(!(values.get(i) instanceof Number)||values.getDouble(i)!=expected[i])throw new IOException("Fixture shape mismatch");
  }
  public static FixturePack importZip(InputStream stream,File dest)throws IOException{
    if(dest.exists())throw new IOException("Fixture destination already exists");
    if(!dest.mkdirs())throw new IOException("Cannot create fixture directory");
    try{
      Set<String> names=new HashSet<>();long total=0;
      try(ZipInputStream zip=new ZipInputStream(stream)){
        ZipEntry entry;byte[] buffer=new byte[65536];
        while((entry=zip.getNextEntry())!=null){
          String n=entry.getName();if(entry.isDirectory()||!(n.equals("manifest.json")||n.matches("[A-Za-z0-9][A-Za-z0-9_.-]{0,79}\\.f32"))||!names.add(n)||names.size()>193)throw new IOException("Invalid fixture ZIP entry");
          long size=0;try(OutputStream out=new FileOutputStream(new File(dest,n))){int len;while((len=zip.read(buffer))!=-1){total+=len;size+=len;if(total>MAX_BYTES||size>(n.equals("manifest.json")?65536:737280))throw new IOException("Fixture pack too large");out.write(buffer,0,len);}}
        }
      }
      return load(dest);
    }catch(IOException|RuntimeException e){Core.delete(dest);throw e;}
  }
}
