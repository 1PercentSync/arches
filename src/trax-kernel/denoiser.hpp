#pragma once
#include "stdafx.hpp"

#include "include.hpp"
#include "custom-instr.hpp"

//Token index of key k of the window at (x0, y0): its 64 tokens row by row, then the 8 above, below, left and right of it.
//A border token outside the grid is replaced by its mirror image about the edge token.
inline static uint32_t den_key_token(uint32_t k, int32_t x0, int32_t y0, int32_t width, int32_t height)
{
	const int32_t i = k;
	int32_t x, y;
	if(i < 64)      x = x0 + i % 8,  y = y0 + i / 8;
	else if(i < 72) x = x0 + i - 64, y = y0 - 1;
	else if(i < 80) x = x0 + i - 72, y = y0 + 8;
	else if(i < 88) x = x0 - 1,      y = y0 + i - 80;
	else            x = x0 + 8,      y = y0 + i - 88;
	if(x < 0) x = 1; else if(x >= width) x = width - 2;
	if(y < 0) y = 1; else if(y >= height) y = height - 2;
	return y * width + x;
}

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
			const int32_t x0 = 8 * (window % (args.den_width / 8)), y0 = 8 * (window / (args.den_width / 8));

			uint32_t checksum = 0; //placeholder for the block: a checksum of the window's key tokens
			for(uint32_t k = 0; k < 96; ++k)
				checksum += (k + 1) * den_key_token(k, x0, y0, args.den_width, args.den_height);
			args.framebuffer[window] = checksum;
		}
		barrier();
	}
}
