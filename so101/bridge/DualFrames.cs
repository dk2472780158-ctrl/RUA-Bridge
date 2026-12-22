using Windows.Graphics.Imaging;
using Windows.Storage.Streams;
using System;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using Windows.Devices.Enumeration;
using Windows.Media.Capture;
using Windows.Media.Capture.Frames;
using System.Diagnostics;
class Frames {
        static T Get<T>(Windows.Foundation.IAsyncOperation<T> op) {
        while(op.Status==Windows.Foundation.AsyncStatus.Started) Thread.Sleep(10);
        return op.GetResults();
    }
    static void Get(Windows.Foundation.IAsyncAction op) {
        while(op.Status==Windows.Foundation.AsyncStatus.Started) Thread.Sleep(10);
        op.GetResults();
    }
    static readonly object gate = new object();
    static long deadline;
    static void Pump(string hw, string name, string role) {
        var devices = Get(DeviceInformation.FindAllAsync(DeviceClass.VideoCapture));
        var cam = devices.Single(d => d.Id.IndexOf(hw,StringComparison.OrdinalIgnoreCase)>=0 && d.Name==name);
        using(var capture=new MediaCapture()) {
            Get(capture.InitializeAsync(new MediaCaptureInitializationSettings{
                VideoDeviceId=cam.Id, StreamingCaptureMode=StreamingCaptureMode.Video,
                SharingMode=MediaCaptureSharingMode.SharedReadOnly,
                MemoryPreference=MediaCaptureMemoryPreference.Cpu }));
            var source=capture.FrameSources.Values.First(x=>x.Info.SourceKind==MediaFrameSourceKind.Color);
            using(var reader=Get(capture.CreateFrameReaderAsync(source))) {
                if(Get(reader.StartAsync())!=MediaFrameReaderStartStatus.Success)throw new Exception("camera start failed "+role);
                Thread.Sleep(500);
                while(DateTimeOffset.UtcNow.ToUnixTimeMilliseconds()<deadline) {
                    Thread.Sleep(200);
                    using(var f=reader.TryAcquireLatestFrame()) {
                        if(f==null || f.VideoMediaFrame==null || f.VideoMediaFrame.SoftwareBitmap==null)continue;
                        long t=DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();
                        using(var photo=SoftwareBitmap.Convert(f.VideoMediaFrame.SoftwareBitmap,BitmapPixelFormat.Bgra8,BitmapAlphaMode.Ignore))
                        using(var ms=new InMemoryRandomAccessStream()) {
                            var enc=Get(BitmapEncoder.CreateAsync(BitmapEncoder.JpegEncoderId,ms));
                            enc.SetSoftwareBitmap(photo);
                            Get(enc.FlushAsync());
                            ms.Seek(0);
                            using(var rd=new DataReader(ms.GetInputStreamAt(0))) {
                                uint n=Get<uint>(rd.LoadAsync((uint)ms.Size));
                                byte[] raw=new byte[n]; rd.ReadBytes(raw);
                                lock(gate)Console.WriteLine(role+" "+t+" "+Convert.ToBase64String(raw));
                            }
                        }
                    }
                }
                Get(reader.StopAsync());
            }
        }
    }
    [MTAThread] static int Main(string[] args) {
        int seconds=int.Parse(args[0]);
        if(seconds<3 || seconds>300)return 2;
        deadline=DateTimeOffset.UtcNow.ToUnixTimeMilliseconds()+seconds*1000;
        var a=Task.Run(()=>Pump("vid_0c45&pid_64ab","Integrated Camera","wrist"));
        Thread.Sleep(650);
        var b=Task.Run(()=>Pump("vid_4a54&pid_5232","Web Camera","fixed"));
        try {return Task.WaitAll(new Task[]{a,b},(seconds+8)*1000)?0:3;}
        catch(Exception e){Console.Error.WriteLine(e.GetBaseException().Message);return 1;}
    }
}
