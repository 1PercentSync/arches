#pragma once
#include "stdafx.hpp"

#include "include.hpp"
#include "custom-instr.hpp"

//Synthetic denoiser: one Swin block over every 8x8 token window, den_passes times, a barrier after each pass
inline static void denoiser(const TRaXKernelArgs& args)
{
	const uint32_t num_windows = (args.den_width / 8) * (args.den_height / 8);
	for(uint32_t pass = 0; pass < args.den_passes; ++pass)
	{
		//fchthrd hands a TM 32 indices at a time, so one window per 32 indices spreads the windows over the TMs
		for(uint32_t index = fchthrd(); index < num_windows * 32; index = fchthrd())
		{
			if(index % 32) continue;
			const uint32_t window = index / 32;
			args.framebuffer[window] = thrdid() | 0x80000000u; //placeholder for the block: the thread that took the window
		}
		barrier();
	}
}
