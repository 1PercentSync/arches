#pragma once

// Shared command-line configuration for Arches and Native Kernel Executables (trax).
// Both parse same --key=value argumets and derive the same scene/camera setup
// Host-only do not include in the RISC-V kernel builds

#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

#include "rtm/rtm.hpp"

namespace Arches {

const static std::vector<std::string> arch_names = {"TRaX", "STRaTA", "STRaTA-RT", "Dual-Streaming", "RIC"};

struct SceneConfig
{
	std::string name;
	rtm::vec3 cam_pos;
	rtm::vec3 cam_target;
	float focal_length;
};

const static std::vector<SceneConfig> scene_configs =
{
	{"cornell-box", rtm::vec3(0, 0.8, 1.8), rtm::vec3(0, 0.8, 0), 12.0f},
	{"sibenik", rtm::vec3(3.0, -13.0, 0.0), rtm::vec3(0, -12.0, 0), 12.0f},
	{"crytek-sponza", rtm::vec3(-900.6f, 150.8f, 120.74f), rtm::vec3(79.7f, 14.0f, -17.4f), 12.0f},
	{"bistro-interior", rtm::vec3(-0.813307f, 2.0811f, -1.28115f), rtm::vec3(0.186693f, 2.0811f, -1.28115f), 24.0f},
	{"intel-sponza", rtm::vec3(-900.6f, 150.8f, 120.74f), rtm::vec3(79.7f, 14.0f, -17.4f), 12.0f},
	{"sponza", rtm::vec3(0.0f, 2.0f, 0.0f), rtm::vec3(90.0f, 0.0f, -1.0f), 12.0f},
	{"san-miguel", rtm::vec3(7.448, 1.014, 12.357), rtm::vec3(8.056, 1.04, 11.563), 12.0f},
	{"hairball", rtm::vec3(0, 0, 10), rtm::vec3(0, 0, 0), 24.0f},
	{"bistro", rtm::vec3(-8.0, 2.0, 2.0), rtm::vec3(0.0f, 1.0f, -1.0f), 12.0f},
};

class SimulationConfig
{
public:
	struct Param
	{
		enum Type { INT, FLOAT, STRING } type;
		union { int i; float f; };
		std::string s;

		Param() {}
	};

	rtm::Camera camera;

private:
	std::map<std::string, Param> _params;

	static std::string default_dataset_dir()
	{
#ifdef ARCHES_DEFAULT_DATASET_DIR
		return ARCHES_DEFAULT_DATASET_DIR;
#else
		return "datasets";
#endif
	}

public:
	// Defaults common to every Arches executable. 
    // Application-specific params (e.g. the simulator's config-dir/kernel-path) are 
    // registered by the caller with set_param() before parse().
	SimulationConfig()
	{
		set_param("logging-interval", 10000);
		set_param("arch-name", "TRaX");
		set_param("max-rays", 0); //0: the hardware preset's RT core ray capacity
		//M2 matrix unit: fixed pipeline cycles added to every computation and error answer, FP16 multiply-adds
		//per cycle, and the largest tile one mma may describe. Placeholder values, not calibrated yet.
		set_param("mma-latency", 16);
		set_param("mma-engines", 1); //matrix engines per TM, each working on one mma at a time
		set_param("mma-macs-per-cycle", 64);
		set_param("mma-descriptor-check", 1); //1: an mma waits for all six descriptor registers; 0 only for control experiments
		set_param("mma-write-ack", 1); //1: answer an mma after DRAM acknowledged its D stores; 0: after they entered the L1
		set_param("mma-max-m", 64); set_param("mma-max-n", 64); set_param("mma-max-k", 64);
		set_param("mma-store-fence", 1); //1: an mma waits for its thread's stores into mma-ordered memory; 0 only for control experiments
		set_param("scratch-bytes", 65536); //M2.7 TM scratchpad size per TM (>= 65536, docs/m2-scratchpad.md)
		set_param("scratch-latency", 4);   //cycles from service to return (placeholder)
		set_param("scratch-banks", 4);     //requests of up to 32 bytes served per cycle (placeholder)
		set_param("mma-ordered-framebuffer", 0); //test hook: treat the framebuffer as mma-ordered memory (mma-fence-test)
		set_param("dataset-dir", default_dataset_dir());
		set_param("scene-name", "sponza");
		set_param("framebuffer-width", 1024);
		set_param("framebuffer-height", 1024);
		set_param("pregen-rays", 0);
		set_param("pregen-bounce", 1);
		set_param("bounces", 0);
		set_param("bvh-preset", 0);
		set_param("bvh-merging", 0);
		set_param("heap-base", 0); //0: follow ELF; experiments may pin an aligned base.
		set_param("pt-regs", 0); //0: count them in the kernel binary
		set_param("stack-size", 0); //0: the hardware preset's bytes of stack per thread
		set_param("max-threads", 0); //0: the hardware preset's limit on threads per TP

		set_param("workload", "pt");
		set_param("rr-width", 64); set_param("rr-height", 64); set_param("rr-seed", 1);
		set_param("rr-first-stage", 0); set_param("rr-stage-count", 11);
		set_param("rr-window-limit", 0); set_param("rr-frame-index", 0); set_param("rr-reset-output", 1); set_param("rr-numeric-probe", 0);
		set_param("rr-sim-tms", 0); set_param("rr-sim-tps", 0);
		set_param("rr-weights", std::string()); set_param("rr-features", std::string()); set_param("rr-features-layout", std::string("pixel"));
		set_param("rr-arena-input", std::string()); set_param("rr-surfaces-input", std::string());
		set_param("rr-dump-dir", std::string()); set_param("rr-output", std::string());
		//Synthetic denoiser
		set_param("den-width", 32);
		set_param("den-height", 32);
		set_param("den-channels", 32);
		set_param("den-passes", 1);
		set_param("den-mma", 0); //1: build the buffers of the -mma denoiser kernels (M2.6c)
		set_param("serial-frames", 2);
		set_param("serial-pt-only", 0);
		set_param("serial-stats", 0);
		set_param("m1-metrics", 0); //Whole-run counter ledger with explicit exit tail.
		set_param("m1-snapshot-dir", std::string()); //Optional host-side raw output evidence.
		set_param("serial-buffers", 1); //Mutable output slots; immutable input/weights remain shared.
		set_param("parallel-split", "tm");
		set_param("pt-share", 50);
		set_param("parallel-frames", 3);
		//Arm NSS v1 Low
		set_param("nss-assets-dir", std::string());
		set_param("nss-output", std::string("nss-out.png"));
		set_param("nss-dump-dir", std::string());
	}

	// Parse --key=value args, resolve arch-id/scene-id, build the camera, and print.
	void parse(int argc, char* argv[])
	{
		for(int i = 1; i < argc; ++i)
		{
			std::string arg(argv[i]);
			size_t split_pos = arg.find('=');
			if(arg.rfind("--", 0) != 0 || split_pos == std::string::npos)
			{
				printf("Error: malformed argument '%s' (expected --key=value)\n", arg.c_str());
				exit(1);
			}
			parse_param(arg.substr(2, split_pos - 2), arg.substr(split_pos + 1));
		}

        if(get_int("pt-regs") < 0 || get_int("pt-regs") > 64)
        {
            printf("Error: pt-regs must be 0 through 64\n");
            exit(1);
        }
        if(get_int("heap-base") < 0)
        {
            printf("Error: heap-base must be nonnegative\n");
            exit(1);
        }
		const auto workload = get_string("workload");
		const bool is_nss = (workload == "nss" || workload == "serial-nss" || workload == "parallel-nss");
		if(workload != "pt" && workload != "rr-e-core" && workload != "parallel-role-test" &&
		   workload != "parallel-work-test" && workload != "parallel" && !is_nss)
		{
			printf("Error: workload must be pt, rr-e-core, parallel-role-test, parallel-work-test, parallel, nss, serial-nss, or parallel-nss\n");
			exit(1);
		}
		if(is_nss && get_string("nss-assets-dir").empty())
		{
			printf("Error: --nss-assets-dir is required for NSS workloads\n");
			exit(1);
		}

		set_param("arch-id", index_of(arch_names, get_string("arch-name"), "arch-name"));

		int scene_id = -1;
		for(int i = 0; i < (int)scene_configs.size(); ++i)
			if(scene_configs[i].name == get_string("scene-name"))
				scene_id = i;
		if(scene_id == -1)
		{
			printf("Error: unknown scene-name '%s'\n", get_string("scene-name").c_str());
			exit(1);
		}
		set_param("scene-id", scene_id);

		if(get_int("serial-frames") < 1)
		{
			printf("Error: serial-frames must be at least 1\n");
			exit(1);
		}

        const int serial_buffers = get_int("serial-buffers");
        if(serial_buffers != 1 && serial_buffers != 2)
        {
            printf("Error: serial-buffers must be 1 or 2\n");
            exit(1);
        }
        if(serial_buffers == 2 && (workload != "pt" || get_int("serial-stats") != 1))
        {
            printf("Error: serial-buffers=2 requires the serial ELF under workload=pt and serial-stats=1\n");
            exit(1);
        }
        const int m1_metrics = get_int("m1-metrics");
        if((m1_metrics != 0 && m1_metrics != 1) ||
           (m1_metrics && workload != "parallel" && !(workload == "pt" && get_int("serial-stats") == 1)))
        {
            printf("Error: m1-metrics must be 0 or 1 and requires parallel or serial-stats\n");
            exit(1);
        }
        if(!get_string("m1-snapshot-dir").empty() &&
           workload != "parallel" && !(workload == "pt" && get_int("serial-stats") == 1))
        {
            printf("Error: m1-snapshot-dir requires parallel or a serial-stats run\n");
            exit(1);
        }
		const int serial_pt_only = get_int("serial-pt-only");
		const int serial_stats = get_int("serial-stats");
		if(serial_pt_only < 0 || serial_pt_only > 1 || serial_stats < 0 || serial_stats > 1)
		{
			printf("Error: serial-pt-only and serial-stats must be 0 or 1\n");
			exit(1);
		}
		if(workload != "pt" && (serial_pt_only || serial_stats))
		{
			printf("Error: serial-pt-only and serial-stats require the serial ELF under --workload=pt\n");
			exit(1);
		}
		if(workload == "parallel-role-test" || workload == "parallel-work-test" || workload == "parallel" || workload == "parallel-nss")
		{
			const auto split = get_string("parallel-split");
			const int pt_share = get_int("pt-share");
			if((split != "tm" && split != "thread") || pt_share < 1 || pt_share > 99)
			{
				printf("Error: parallel-split must be tm or thread, and pt-share must be 1 through 99\n");
				exit(1);
			}
			if(workload == "parallel-nss" && split != "tm")
			{
				printf("Error: parallel-nss uses ByTM spatial partitioning (--parallel-split=tm)\n");
				exit(1);
			}
		}

		if(workload == "parallel" && (get_int("parallel-frames") < 2 || get_int("den-passes") != 1))
		{
			printf("Error: parallel requires at least two frames and exactly one denoiser pass per frame\n");
			exit(1);
		}

		//8x8 token windows, channels / 8 MLP branches
		if(get_int("den-width") < 8 || get_int("den-width") % 8 || get_int("den-height") < 8 || get_int("den-height") % 8 ||
			get_int("den-channels") < 8 || get_int("den-channels") % 8 || get_int("den-passes") < 1)
		{
			printf("Error: den-width, den-height and den-channels must be positive multiples of 8, den-passes at least 1\n");
			exit(1);
		}

		camera = rtm::Camera(get_int("framebuffer-width"), get_int("framebuffer-height"),
			scene_configs[scene_id].focal_length, scene_configs[scene_id].cam_pos, scene_configs[scene_id].cam_target);

		print();
	}

	int get_int(const std::string& key) const { return find(key, Param::INT)->second.i; }
	float get_float(const std::string& key) const { return find(key, Param::FLOAT)->second.f; }
	std::string get_string(const std::string& key) const { return find(key, Param::STRING)->second.s; }

	//Denoiser fields of the kernel arguments, shared by the simulator and the native kernel
	template <typename KernelArgs>
	void get_denoiser_config(KernelArgs& args) const
	{
		args.den_width = get_int("den-width");
		args.den_height = get_int("den-height");
		args.den_channels = get_int("den-channels");
		args.den_heads = args.den_channels <= 64 ? 2 : args.den_channels <= 128 ? 4 : 8; //as DLSS RR's levels
		args.den_passes = get_int("den-passes");
		args.den_regions = 2; //Separate input and output grids. Chained passes require cache coherence.
		args.den_mma = get_int("den-mma") != 0;
	}

	void set_param(const std::string& key, int value) { _params[key].type = Param::INT; _params[key].i = value; }
	void set_param(const std::string& key, float value) { _params[key].type = Param::FLOAT; _params[key].f = value; }
	void set_param(const std::string& key, const std::string& value) { _params[key].type = Param::STRING; _params[key].s = value; }

	void parse_param(const std::string& key, const std::string& str)
	{
		auto a = _params.find(key);
		if(a == _params.end())
		{
			printf("Error: unknown parameter '--%s'\n", key.c_str());
			exit(1);
		}

		try
		{
			if(a->second.type == Param::INT)        a->second.i = std::stoi(str);
			else if(a->second.type == Param::FLOAT) a->second.f = std::stof(str);
			else                                    a->second.s = str;
		}
		catch(const std::exception&)
		{
			printf("Error: invalid value '%s' for parameter '--%s'\n", str.c_str(), key.c_str());
			exit(1);
		}
	}

	void print() const
	{
		printf("Simulation Parameters\n");
		for(const auto& a : _params)
		{
			if(a.second.type == Param::INT)        printf("%s: %d\n", a.first.c_str(), a.second.i);
			else if(a.second.type == Param::FLOAT) printf("%s: %f\n", a.first.c_str(), a.second.f);
			else                                   printf("%s: %s\n", a.first.c_str(), a.second.s.c_str());
		}
		printf("\n");
	}

private:
	std::map<std::string, Param>::const_iterator find(const std::string& key, Param::Type type) const
	{
		auto a = _params.find(key);
		if(a == _params.end() || a->second.type != type)
		{
			printf("Error: missing or wrong-typed parameter '%s'\n", key.c_str());
			exit(1);
		}
		return a;
	}

	static int index_of(const std::vector<std::string>& names, const std::string& value, const char* what)
	{
		for(int i = 0; i < (int)names.size(); ++i)
			if(names[i] == value)
				return i;
		printf("Error: unknown %s '%s'\n", what, value.c_str());
		exit(1);
	}
};

}
