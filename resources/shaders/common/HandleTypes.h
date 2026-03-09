/*
 * HandleTypes.h
 *
 *  Created on: 13 mars 2023
 *      Author: Briac
 */

#ifndef COMMON_HANDLETYPES_H_
#define COMMON_HANDLETYPES_H_


struct texture_handle{
	uint64_t tex; // can be converted to a sampler variable
	uint64_t img; // can be converted to an image variable
};

struct buffer_handle{
	uint64_t ptr; // void* pointer
	int64_t size; // number of elements in the buffer
};



#endif /* COMMON_HANDLETYPES_H_ */
