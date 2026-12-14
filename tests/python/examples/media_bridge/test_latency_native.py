# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import subprocess

from test_stereo import repo_root


def test_clock_qualification_and_timing_wire(tmp_path):
    root = repo_root()
    source = tmp_path / "timing.cpp"
    source.write_text(
        f'#include "{root}/examples/media_bridge/receiver/latency.hpp"\n'
        "#include <media_profiling/video_timing.hpp>\n"
        + r"""
#include <cassert>
int main() {
    using latency::ClockSample;
    const std::uint64_t t=10'000'000'000ULL;
    std::vector<ClockSample> s={{t,t+2'000'000,t+101'000'000},
                             {t+500'000'000,t+502'000'000,t+601'000'000}};
    auto q=latency::qualify(s,t+250'000'000);
    assert(q && std::abs(q->value-100'000'000)<1 && q->uncertainty<1'100'000);
    assert(!latency::qualify(s,t-1));
    assert(!latency::qualify(s,t+6'000'000'000));
    s[1].remote+=20'000'000;assert(!latency::qualify(s,t+250'000'000));
    s[0].end=s[0].begin-1;assert(!latency::qualify(s,t+250'000'000));
    isaaccapture::media_transport::FrameTiming a{{1,2,3,4,5,6},789};
    auto bytes=timing::pack(a);auto b=timing::unpack(bytes);
    assert(b && b->boot_id==789 && b->sender_ns==a.sender_ns);
    auto wrapped = timing::envelope(123, bytes);
    assert(timing::access_unit_sequence(wrapped)==123);
    assert(timing::unpack(wrapped)->sender_ns==a.sender_ns);
    assert(!timing::unpack(timing::envelope(124, {})));
    assert(timing::access_unit_sequence(timing::envelope(0, {}))==0);
    assert(!timing::access_unit_sequence(bytes));
    wrapped.pop_back();assert(!timing::access_unit_sequence(wrapped));
    bytes.pop_back();assert(!timing::unpack(bytes));
    a.sender_ns[2]=1;assert(!timing::unpack(timing::pack(a)));
    a.sender_ns[2]=3;bytes=timing::pack(a);bytes[3]=2;assert(!timing::unpack(bytes));
}
"""
    )
    binary = tmp_path / "timing"
    subprocess.run(
        [
            "c++",
            "-std=c++20",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            str(root / "src/core/media_transport/cpp/inc"),
            "-I",
            str(root / "src/core/media_profiling/inc"),
            str(source),
            "-o",
            str(binary),
        ],
        check=True,
    )
    subprocess.run([str(binary)], check=True)


def test_reporting_modes(tmp_path):
    root = repo_root()
    source = tmp_path / "report.cpp"
    source.write_text(
        f'#include "{root}/examples/media_bridge/receiver/latency.hpp"\n'
        + "#include <cassert>\n"
        + r"""
int main(int, char** argv){
 using namespace isaaccapture::media_transport;
 auto t=latency::now();
 std::string file=argv[1];
 {std::ofstream f(file);f<<"MB_CLOCK_1 7\n"<<t-100000000<<' '<<t-98000000<<' '<<t-99000000<<'\n'<<t+100000000<<' '<<t+102000000<<' '<<t+101000000<<'\n';}
 DecodedFrame f; f.timing=FrameTiming{{t-11000000,t-10000000,t-9000000,t-8000000,t-7000000,t-6000000},7};
 f.transport_available_ns=t-5000000;f.decode_begin_ns=t-4000000;f.decode_ready_ns=t-3000000;
 for(bool verbose:{false,true}) {latency::Report r(file);r.add("eye",f,t-2000000,t-1000000,t);r.update();std::ostringstream out;auto title=r.print(out,verbose);assert(title.find("11.0 ms")!=std::string::npos);assert((out.str().find("encoder begin")!=std::string::npos)==verbose);}
 latency::Report processed(file);processed.add("eye",f,t-2000000,t-1000000,t,t-900000,t-400000);processed.update();std::ostringstream detail;auto summary=processed.print(detail,true);assert(summary.find("11.0 ms")!=std::string::npos);assert(detail.str().find("GPU processing")!=std::string::npos);assert(detail.str().find("0.50 ms")!=std::string::npos);
 latency::Report disabled(file, false);disabled.add("eye",f,t,t,t);disabled.update();std::ostringstream silent;disabled.print(silent,false);assert(silent.str().empty());
 latency::Report noClock("");std::ostringstream out;noClock.print(out,false);assert(out.str().find("--clock-file")!=std::string::npos);
 latency::Report noTiming(file);f.timing.reset();noTiming.add("eye",f,t,t,t);noTiming.update();out.str("");noTiming.print(out,false,"provider lacks receive timing");assert(out.str().find("provider lacks")!=std::string::npos);
 out.str("");noTiming.print(out,false);assert(out.str().find("frames lack sender timing")==std::string::npos);
}
"""
    )
    binary = tmp_path / "report"
    subprocess.run(
        [
            "c++",
            "-std=c++20",
            "-I",
            str(root / "src/core/media_transport/cpp/inc"),
            "-I",
            str(root / "src/core/media_profiling/inc"),
            str(source),
            "-o",
            str(binary),
        ],
        check=True,
    )
    subprocess.run([str(binary), str(tmp_path / "clock.txt")], check=True)
