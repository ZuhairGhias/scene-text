package org.cs521.benchmark;
import java.io.*;
import java.security.*;
import java.util.*;
import java.util.zip.*;
/** Platform-independent validation and statistics, shared by the app and JVM tests. */
public final class Core {
  private static double[] sorted(double[] a){
    if(a.length==0)throw new IllegalArgumentException("No completed samples");
    double[] b=a.clone();for(double x:b)if(!Double.isFinite(x)||x<0)throw new IllegalArgumentException("Invalid timing");
    Arrays.sort(b);return b;
  }
  public static double median(double[] a){double[] b=sorted(a);int n=b.length;return n%2==0?(b[n/2-1]+b[n/2])/2:b[n/2];}
  public static double percentile95(double[] a){double[] b=sorted(a);return b[(int)Math.ceil(.95*b.length)-1];}
  public static final class Agreement { public boolean pass=true,finite=true;public double maxAbs=0,meanAbs=0;public int flipped=0; }
  public static Agreement compare(float[] actual,float[] ref,double rtol,double atol){
    if(actual.length!=ref.length||actual.length==0)throw new IllegalArgumentException("Output shape mismatch");
    Agreement a=new Agreement();double sum=0;
    for(int i=0;i<ref.length;i++){
      if(!Float.isFinite(actual[i])||!Float.isFinite(ref[i])){a.finite=false;a.pass=false;continue;}
      double d=Math.abs((double)actual[i]-ref[i]);a.maxAbs=Math.max(a.maxAbs,d);sum+=d;
      if(d>atol+rtol*Math.abs(ref[i]))a.pass=false;
      if((actual[i]>.3f)!=(ref[i]>.3f))a.flipped++;
    }
    a.meanAbs=sum/ref.length;return a;
  }
  public static String sha256(File f)throws Exception{
    MessageDigest d=MessageDigest.getInstance("SHA-256");try(InputStream in=new FileInputStream(f)){byte[] b=new byte[65536];int n;while((n=in.read(b))!=-1)d.update(b,0,n);}
    StringBuilder s=new StringBuilder();for(byte b:d.digest())s.append(String.format(Locale.ROOT,"%02x",b&255));return s.toString();
  }
  public static void extract(InputStream input,File dest,long maxBytes)throws IOException{
    if(dest.exists())throw new IOException("Import destination already exists");
    if(!dest.mkdirs())throw new IOException("Cannot create import directory");
    Set<String> names=new HashSet<>();long total=0;
    try(ZipInputStream z=new ZipInputStream(input)){
      ZipEntry e;byte[] b=new byte[65536];
      while((e=z.getNextEntry())!=null){
        String name=e.getName();
        if(e.isDirectory()||!(name.equals("manifest.json")||name.equals("model.vmfb"))||!names.add(name))throw new IOException("Bundle must contain only manifest.json and model.vmfb");
        long size=0;try(OutputStream out=new FileOutputStream(new File(dest,name))){int n;while((n=z.read(b))!=-1){total+=n;size+=n;if(total>maxBytes||(name.equals("manifest.json")&&size>65536))throw new IOException("Bundle too large");out.write(b,0,n);}}
      }
      if(names.size()!=2)throw new IOException("Bundle is missing manifest or model");
    }catch(IOException|RuntimeException e){delete(dest);throw e;}
  }
  public static void delete(File f){if(f.isDirectory()){File[] fs=f.listFiles();if(fs!=null)for(File c:fs)delete(c);}if(f.exists()&&!f.delete())throw new IllegalStateException("Cannot remove "+f);}
}
