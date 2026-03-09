#include "VolumeRendering.cuh"
#include "Common.cuh"

using namespace glm;

// https://www.reedbeta.com/blog/hash-functions-for-gpu-rendering/
__device__ inline uint rand_pcg(uint& rng_state)
{
    uint state = rng_state;
    rng_state = rng_state * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

__device__ inline float rand_uniform_float(uint& rng_state){
	return rand_pcg(rng_state) * (1.0f / 4294967296.0f);
}

// converts the viewpoint and pixel coordinates to a ray in 3D space.
__device__ inline void computeRay(const ViewpointData& viewpointData, const ivec2 pixelCoords,
		vec3& camPos, // position of the camera
		vec3& ray,    // unit ray direction
		uint& rng_state) {

	vec2 offset = vec2(rand_uniform_float(rng_state), rand_uniform_float(rng_state));

	// the projection equation is:
	// (u, v, 1)^T = K [R T] (x, y, z, 1)^T   -the equality holds up to a multiplicative factor (the depth)
	// we invert the projection to get a ray.
	const vec3 ndc = inverse(viewpointData.K) * vec3(vec2(pixelCoords) + offset, 1.0f);
	ray = normalize(transpose(viewpointData.R) * ndc);
	camPos = -transpose(viewpointData.R) * viewpointData.T;
}

// tests the intersection of the ray with the unit box [-1, +1]^3
__device__ inline bool rayVSbox(vec3 camPos, vec3 ray, float& tmin, float& tmax) {
	const vec3 ray_inv = 1.0f / ray;
	const vec3 minCorner = vec3(-1.0f);
	const vec3 maxCorner = vec3(+1.0f);

	float tx1 = (minCorner.x - camPos.x) * ray_inv.x;
	float tx2 = (maxCorner.x - camPos.x) * ray_inv.x;

	tmin = min(tx1, tx2);
	tmax = max(tx1, tx2);

	float ty1 = (minCorner.y - camPos.y) * ray_inv.y;
	float ty2 = (maxCorner.y - camPos.y) * ray_inv.y;

	tmin = max(tmin, min(ty1, ty2));
	tmax = min(tmax, max(ty1, ty2));

	float tz1 = (minCorner.z - camPos.z) * ray_inv.z;
	float tz2 = (maxCorner.z - camPos.z) * ray_inv.z;

	tmin = max(tmin, min(tz1, tz2));
	tmax = min(tmax, max(tz1, tz2));

 	return tmax >= max(0.0f, tmin);
}

// Read the given texel
__device__ inline vec4 readTexel(CudaBuffer<Half4>& voxels, ivec3 coord, int R){
	// Half4 d;
    // d.data = surf3Dread<uint2>(voxels, coord.x * sizeof(uint2), coord.y, coord.z);
    // return d.toVec4();
	const int offset = getVoxelIndex(coord, R);
	return voxels.load(offset).toVec4();
}

// atomicAdd on 4 fp16 values
__device__ inline void accumulateTexel(CudaBuffer<Half4>& voxel_grads, ivec3 coord, vec4 grad, int R){
	const int offset = getVoxelIndex(coord, R);
	voxel_grads.ReduceAddHalf4(offset, Half4(grad));
}

/**
 * Tri-linear interpolation of the voxel grid
 */
__device__ inline bool lerpVoxels(CudaGridData& gridData, const vec3 worldPos, vec4& value){
    const int resolution = gridData.resolution;
	const vec3 coord = (worldPos * 0.5f + 0.5f) * (float)resolution - 0.5f;
	const vec3 f = fract(coord);
	const ivec3 texel = ivec3(coord);

	if(any(lessThan(coord, vec3(0.0f))) || any(greaterThanEqual(coord, vec3(resolution-1)))){
        value = vec4(0.0f);
		return false;
	}

	const bool valid = testVoxelOccupancy(gridData, coord);
	if(!valid){
        value = vec4(0.0f);
		return false;
	}

	const float weights[8] = {
		((1.0f-f.x) * (1.0f-f.y) * (1.0f-f.z)),
		(f.x        * (1.0f-f.y) * (1.0f-f.z)),
		((1.0f-f.x) * f.y        * (1.0f-f.z)),
		(f.x        * f.y        * (1.0f-f.z)),
		((1.0f-f.x) * (1.0f-f.y) * f.z       ),
		(f.x        * (1.0f-f.y) * f.z       ),
		((1.0f-f.x) * f.y        * f.z       ),
		(f.x        * f.y        * f.z       ),
	};

	// sampler3D voxels = gridData.voxels;
    
	const vec4 v000 = readTexel(gridData.voxels, texel + ivec3(0,0,0), gridData.resolution);
	const vec4 v100 = readTexel(gridData.voxels, texel + ivec3(1,0,0), gridData.resolution);
	const vec4 v010 = readTexel(gridData.voxels, texel + ivec3(0,1,0), gridData.resolution);
	const vec4 v110 = readTexel(gridData.voxels, texel + ivec3(1,1,0), gridData.resolution);
	const vec4 v001 = readTexel(gridData.voxels, texel + ivec3(0,0,1), gridData.resolution);
	const vec4 v101 = readTexel(gridData.voxels, texel + ivec3(1,0,1), gridData.resolution);
	const vec4 v011 = readTexel(gridData.voxels, texel + ivec3(0,1,1), gridData.resolution);
	const vec4 v111 = readTexel(gridData.voxels, texel + ivec3(1,1,1), gridData.resolution);

	value = vec4(0.0f);
	value += v000 * weights[0];
	value += v100 * weights[1];
	value += v010 * weights[2];
	value += v110 * weights[3];
	value += v001 * weights[4];
	value += v101 * weights[5];
	value += v011 * weights[6];
	value += v111 * weights[7];

    return true;
}

/**
 * Accumulate the gradients in a 3D array, taking into account the tri-linear interpolation.
 */
__device__ inline void writeGradients(CudaGridData& gridData, const vec3 worldPos, vec4 grads, int iteration){
    const int resolution = gridData.resolution;
	const vec3 coord = (worldPos * 0.5f + 0.5f) * (float)resolution - 0.5f;
	const vec3 f = fract(coord);
	const ivec3 texel = ivec3(coord);

	if(all(lessThan(abs(grads), vec4(1E-5f)))){
		return;
	}

	const bool approximate_backward = false;

	if(approximate_backward){
        const int x = blockIdx.x * blockDim.x + threadIdx.x;
        const int y = blockIdx.y * blockDim.y + threadIdx.y;
		// select a random voxel out of the 8 nearest voxels to write the gradient to.
		const int k = int(y) * 1644879 + int(x) * 2147483647 + iteration * 248977;
		accumulateTexel(gridData.voxels_grads, texel + (ivec3(k,k>>1,k>>2)&1), grads, gridData.resolution);
	}else{
		// write the gradient to the 8 nearest voxels, taking into account the tri-linear interpolation weights
		const float weights[8] = {
			((1.0f-f.x) * (1.0f-f.y) * (1.0f-f.z)),
			(f.x        * (1.0f-f.y) * (1.0f-f.z)),
			((1.0f-f.x) * f.y        * (1.0f-f.z)),
			(f.x        * f.y        * (1.0f-f.z)),
			((1.0f-f.x) * (1.0f-f.y) * f.z       ),
			(f.x        * (1.0f-f.y) * f.z       ),
			((1.0f-f.x) * f.y        * f.z       ),
			(f.x        * f.y        * f.z       ),
		};

		accumulateTexel(gridData.voxels_grads, texel + ivec3(0,0,0), grads * weights[0], gridData.resolution);
		accumulateTexel(gridData.voxels_grads, texel + ivec3(1,0,0), grads * weights[1], gridData.resolution);
		accumulateTexel(gridData.voxels_grads, texel + ivec3(0,1,0), grads * weights[2], gridData.resolution);
		accumulateTexel(gridData.voxels_grads, texel + ivec3(1,1,0), grads * weights[3], gridData.resolution);
		accumulateTexel(gridData.voxels_grads, texel + ivec3(0,0,1), grads * weights[4], gridData.resolution);
		accumulateTexel(gridData.voxels_grads, texel + ivec3(1,0,1), grads * weights[5], gridData.resolution);
		accumulateTexel(gridData.voxels_grads, texel + ivec3(0,1,1), grads * weights[6], gridData.resolution);
		accumulateTexel(gridData.voxels_grads, texel + ivec3(1,1,1), grads * weights[7], gridData.resolution);
	}

}

/**
 * Performs the volumetric ray marching.
 * returns the integrated color and transmittance as an rgba tuple.
 */
__device__ inline vec4 trace_ray(
    ViewpointData& viewpointData,
    CudaGridData& gridData,
	vec3 camPos,               // position of the camera
	vec3 ray,                  // unit ray direction
	uint& rng_state,           // random state
	const vec4 rendered_color, // color and transmittance computed during the forward pass
	const vec4 pixel_gradient, // derivatives of the loss with respect to the color and transmittance
	const bool backward,       // true to perform the backward pass, false for the forward pass
	const vec3 rendered_depth_moments,
	vec3& depth_moments,
	const float DepthReg,
	float& depth_loss
){

	// integrated color and transmittance at infinity,
	// valid only if backward is true
	const float Tinf = rendered_color.w;
	const vec3 Cinf = vec3(rendered_color);

	// derivatives of the per-pixel loss with respect to Cinf and Tinf,
	// valid only if backward is true
	const vec3 dLoss_dCinf = vec3(pixel_gradient);
	const float dLoss_dTinf = pixel_gradient.w;

	// search for an intersection with the unit box [-1, +1]^3
	float tmin, tmax;
	const bool ok = rayVSbox(camPos, ray, tmin, tmax);
	// make sure tmin >= 0.0f in case the camera is inside the unit box.
	tmin = max(tmin, 0.0f);

	// integrated color and transmittance
	vec3 Cpartial = vec3(0.0f, 0.0f, 0.0f);
	float Tpartial = 1.0f;
	depth_moments = vec3(0.0f);
	depth_loss = 0.0f;

	if(!ok){
		// the ray missed the box
		return vec4(Cpartial, Tpartial);
	}

	const int resolution = gridData.resolution;
	const float voxel_size = 2.0f / resolution;
	const float step = voxel_size * sqrt(3.0f) / 2.0f;
	
	tmin = ceil(tmin / step) * step;
	tmax = floor(tmax / step) * step;

	tmin += rand_uniform_float(rng_state) * step;

	const float densityMultiplier = 20.0f;

	int iteration = 0;
	for(float t = tmin; t < tmax; t += step) {
		const vec3 worldPos = camPos + ray * t;
		vec4 value;
		const bool ok = lerpVoxels(gridData, worldPos, value); // interpolate at the sample's location

        if(ok){
            const vec3 color = vec3(value);
			const float density = value.w;
            const float activated_density = softplus(density); // apply a non-linarity on the density to be able to have sharp object boundaries
			const float alpha = __expf( - densityMultiplier * activated_density * step); // convert density to opacity
    
            // accumulate the color
			const float weight = (1.0f - alpha) * Tpartial;
            Cpartial += color * weight;
			depth_moments += vec3(1.0f, t, t*t) * weight;
    
            if(backward){
                // accumulate the gradients during the backward pass
    
                // partial derivatives
                const vec3 dCinf_dcolor = vec3((1.0f - alpha) * Tpartial);
                const vec3 dCinf_dalpha = -color * Tpartial + (Cinf - Cpartial) / alpha;
                const float dTinf_dalpha = Tinf / alpha;

				float d_depth_loss_dalpha = 0.0f;
				if(rendered_depth_moments.x > 0.5f){
					const float M0 = rendered_depth_moments.x, M1 = rendered_depth_moments.y, M2 = rendered_depth_moments.z;
					const float t_star = M1 / M0;
					const vec3 q = vec3(t_star*t_star, -2.0f * t_star, 1.0f);
					const float Dinf = dot(q, rendered_depth_moments); 
					const float Dpartial = dot(q, depth_moments);
					const float delta = (t_star - t) * (t_star - t);
					// The depth regularization loss is like this:
					depth_loss += delta * weight * DepthReg; 
					// It penalizes depth variance along the rays
					// We don't compute partial derivatives with respect to t_star to simplify a bit.
					d_depth_loss_dalpha = (-delta * Tpartial + (Dinf - Dpartial) / alpha) * DepthReg;
				}
    
                // apply the chain rule
                const vec3 dLoss_dcolor = dLoss_dCinf * dCinf_dcolor;
                const float dLoss_dalpha = dot(dLoss_dCinf, dCinf_dalpha) + dLoss_dTinf * dTinf_dalpha + d_depth_loss_dalpha;
				const float dLoss_d_activated_density = dLoss_dalpha * alpha * -step * densityMultiplier;
				const float dLoss_d_density = dLoss_d_activated_density * d_softplus(activated_density);
    
                const vec4 gradient = vec4(dLoss_dcolor, dLoss_d_density);
                writeGradients(gridData, worldPos, gradient, iteration);
            }

            // accumulate the transmittance
            Tpartial *= alpha;
		}

		iteration++;
		if(Tpartial < 1.0E-3f){
			Tpartial = 0.0f;
			break; // return early if the transmittance is too low
		}
	}
	
	return vec4(Cpartial, Tpartial);
}

__launch_bounds__(64) __global__ void VolumeRender_FWD(ViewpointData viewpointData, CudaGridData gridData){
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
	const ivec2 pixelCoords = ivec2(x, y);

	uint rng_state = viewpointData.seed + (pixelCoords.x + pixelCoords.y * (blockDim.x * gridDim.x));
	rng_state = rand_pcg(rng_state);

	// convert the viewpoint and pixel coordinates to a ray in 3D space.
	vec3 camPos, ray;
	computeRay(viewpointData, pixelCoords, camPos, ray, rng_state);

	vec3 rendered_depth_moments = vec3(0.0f);
	vec3 depth_moments = vec3(0.0f);
	float depth_loss = 0.0f;

	// perform the volumetric rendering
	vec4 v = trace_ray(viewpointData, gridData, camPos, ray, rng_state, vec4(0.0f), vec4(0.0f), false, rendered_depth_moments, depth_moments, 0.0f, depth_loss);

	// const ivec2 m = viewpointData.mousePos;
	// if(x == m.x && y == m.y){
	// 	printf("Pixel: %d %d | %.3f %.3f %.3f %.3f \n", m.x, m.y, v.x, v.y, v.z, v.w);
	// }

	// store the result
    if(x < viewpointData.width && y < viewpointData.height){
        surf2Dwrite<float4>(make_float4(v.x, v.y, v.z, v.w), viewpointData.dst, x*sizeof(float4), y);
        if(viewpointData.depth_img)
			surf2Dwrite<float4>(make_float4(depth_moments.x, depth_moments.y, depth_moments.z, 0.0f), viewpointData.depth_img, x*sizeof(float4), y);
    }
    
}

__launch_bounds__(64) __global__ void VolumeRender_BWD(ViewpointData viewpointData, CudaGridData gridData, float DepthReg){
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
	const ivec2 pixelCoords = ivec2(x, y);

	uint rng_state = viewpointData.seed + (pixelCoords.x + pixelCoords.y * (blockDim.x * gridDim.x));
	rng_state = rand_pcg(rng_state);

	// convert the viewpoint and pixel coordinates to a ray in 3D space.
	vec3 camPos, ray;
	computeRay(viewpointData, pixelCoords, camPos, ray, rng_state);

    vec4 renderedColor = vec4(0.0f), pixelGradient = vec4(0.0f);
	vec3 rendered_depth_moments = vec3(0.0f), depth_moments = vec3(0.0f);
	float depth_loss = 0.0f;

    if(x < viewpointData.width && y < viewpointData.height){
        // fetch the color and transmittance computed during the forward pass
        float4 r;
        r = surf2Dread<float4>(viewpointData.dst, x*sizeof(float4), y);
        renderedColor = vec4(r.x, r.y, r.z, r.w);
        // fetch the derivatives of the loss with respect to the color and transmittance
        r = surf2Dread<float4>(viewpointData.grad_img, x*sizeof(float4), y);
        pixelGradient = vec4(r.x, r.y, r.z, r.w);
		r = surf2Dread<float4>(viewpointData.depth_img, x*sizeof(float4), y);
		rendered_depth_moments = vec3(r.x, r.y, r.z);
    }

	// perform the volumetric rendering
	// we don't care about the returned value
	const vec4 v = trace_ray(viewpointData, gridData, camPos, ray, rng_state, renderedColor, pixelGradient, true, rendered_depth_moments, depth_moments, DepthReg, depth_loss);

	if(x < viewpointData.width && y < viewpointData.height){
		surf2Dwrite<float4>(make_float4(depth_moments.x, depth_moments.y, depth_moments.z, depth_loss), viewpointData.depth_img, x*sizeof(float4), y);
    }

}

void VolumeRendering::Render(ViewpointData& viewpointData, CudaGridData& gridData){

	const ivec2 groups = ivec2(viewpointData.width + 7, viewpointData.height + 7) / 8;
	VolumeRender_FWD<<<dim3(groups.x, groups.y), dim3(8, 8)>>>(viewpointData, gridData);
    CudaBufferProcessBoundsCheckErrors();
    
}

void VolumeRendering::Render_BWD(ViewpointData& viewpointData, CudaGridData& gridData, float DepthReg){

	const ivec2 groups = ivec2(viewpointData.width + 7, viewpointData.height + 7) / 8;
	VolumeRender_BWD<<<dim3(groups.x, groups.y), dim3(8, 8)>>>(viewpointData, gridData, DepthReg);
    CudaBufferProcessBoundsCheckErrors();
    
}