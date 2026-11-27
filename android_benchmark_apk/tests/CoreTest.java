package org.cs521.benchmark;
import java.io.*;
import java.util.*;
import java.util.zip.*;
public class CoreTest {
  static void check(boolean v,String m){if(!v)throw new AssertionError(m);}
  static void reject(Runnable r){try{r.run();}catch(IllegalArgumentException e){return;}throw new AssertionError("invalid input accepted");}
  public static void main(String[] args)throws Exception{
    check(Core.median(new double[]{4,1,3,2})==2.5,"even median");
    double[] x=new double[50];for(int i=0;i<50;i++)x[i]=i+1;
    check(Core.percentile95(x)==48,"nearest rank p95");
    reject(()->Core.median(new double[0]));
    reject(()->Core.median(new double[]{Double.NaN}));
    check(Core.compare(new float[]{1,2},new float[]{1,2},1e-4,1e-4).pass,"identical");
    check(!Core.compare(new float[]{Float.NaN},new float[]{1},1e-4,1e-4).finite,"NaN must fail");
    check(!Core.compare(new float[]{2},new float[]{1},1e-4,1e-4).pass,"wrong output passes");
    reject(()->Core.compare(new float[]{1,2},new float[]{1},1e-4,1e-4));
    File temp=java.nio.file.Files.createTempDirectory("bundle-tests").toFile();
    for(String name:new String[]{"../escaped","/absolute","nested/model.vmfb","unexpected"}){
      ByteArrayOutputStream b=new ByteArrayOutputStream();try(ZipOutputStream z=new ZipOutputStream(b)){z.putNextEntry(new ZipEntry(name));z.write(1);z.closeEntry();}
      try{Core.extract(new ByteArrayInputStream(b.toByteArray()),new File(temp,"bad"),32);throw new AssertionError("unsafe ZIP accepted");}catch(IOException expected){}
    }
    ByteArrayOutputStream b=new ByteArrayOutputStream();try(ZipOutputStream z=new ZipOutputStream(b)){for(String name:new String[]{"manifest.json","model.vmfb"}){z.putNextEntry(new ZipEntry(name));z.write(new byte[20]);z.closeEntry();}}
    try{Core.extract(new ByteArrayInputStream(b.toByteArray()),new File(temp,"large"),32);throw new AssertionError("size limit ignored");}catch(IOException expected){}
    Core.extract(new ByteArrayInputStream(b.toByteArray()),new File(temp,"good"),64);
    check(new File(temp,"good/model.vmfb").length()==20,"valid bundle extraction");
    Core.delete(temp);
    System.out.println("PASS: statistics, numerical checks, ZIP traversal/size/valid extraction");
  }
}
