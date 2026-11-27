package org.cs521.benchmark;
import android.content.Context;
import java.io.*;
import java.nio.*;
import org.json.*;
public final class Fixtures {
  public static final String REVISION="e4a3b0405d7d23554da26403658d0e8c3c5ecf25";
  public static final String DBNET="dbnet-small-v1", ADD="addition-v1";
  public static int[] inputShape(String fixture){return ADD.equals(fixture)?new int[]{4}:new int[]{1,3,192,320};}
  public static int[] outputShape(String fixture){return ADD.equals(fixture)?new int[]{4}:new int[]{1,192,320};}
  public static float[] floats(Context c,String asset,int count)throws IOException{
    byte[] b=new byte[count*4];try(InputStream in=c.getAssets().open(asset)){int offset=0,n;while(offset<b.length&&(n=in.read(b,offset,b.length-offset))!=-1)offset+=n;if(offset!=b.length||in.read()!=-1)throw new IOException("Fixture length mismatch");}
    float[] f=new float[count];ByteBuffer.wrap(b).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(f);return f;
  }
  public static float[][] inputs(Context c,String id)throws IOException{return ADD.equals(id)?new float[][]{{1,2,3,4},{10,20,30,40}}:new float[][]{floats(c,"fixtures/input.f32",184320)};}
  public static float[] reference(Context c,String id)throws IOException{return ADD.equals(id)?new float[]{11,22,33,44}:floats(c,"fixtures/reference.f32",61440);}
  public static String tensorHash(float[][] arrays)throws Exception{
    java.security.MessageDigest digest=java.security.MessageDigest.getInstance("SHA-256");
    for(float[] array:arrays){ByteBuffer b=ByteBuffer.allocate(array.length*4).order(ByteOrder.LITTLE_ENDIAN);b.asFloatBuffer().put(array);digest.update(b.array());}
    StringBuilder hex=new StringBuilder();for(byte v:digest.digest())hex.append(String.format(java.util.Locale.ROOT,"%02x",v&255));return hex.toString();
  }
  public static String text(File f)throws IOException{try(InputStream in=new FileInputStream(f)){ByteArrayOutputStream b=new ByteArrayOutputStream();byte[] buf=new byte[8192];int n;while((n=in.read(buf))!=-1)b.write(buf,0,n);return b.toString("UTF-8");}}
  public static JSONObject fixtureInfo(Context c)throws Exception{try(InputStream in=c.getAssets().open("fixtures/metadata.json")){ByteArrayOutputStream b=new ByteArrayOutputStream();byte[] buf=new byte[8192];int n;while((n=in.read(buf))!=-1)b.write(buf,0,n);return new JSONObject(b.toString("UTF-8"));}}
  public static void asset(Context c,String name,File dst)throws IOException{try(InputStream in=c.getAssets().open(name);OutputStream out=new FileOutputStream(dst)){byte[] b=new byte[65536];int n;while((n=in.read(b))!=-1)out.write(b,0,n);}}
}
