#include <iostream>
#include <string>
#include <thread>
#include <signal.h>

#include "Window.cuh"

static void my_terminate_handler() {
	std::cout << "Unhandled exception" << std::endl;
	std::abort();
}

extern "C" void handle_aborts(int signal_number)
{
	switch(signal_number){
	case SIGABRT:
		std::cout <<"SIGABRT";
		break;
	case SIGSEGV:
		std::cout <<"SIGSEGV";
		break;
	case SIGTERM:
		std::cout <<"SIGTERM";
		break;
	case SIGFPE:
		std::cout <<"SIGFPE";
		break;
	default:
		std::cout <<signal_number;
		break;
	}
    std::cout << " signal received, shutting down." <<std::endl;
    std::flush(std::cout);

    signal(signal_number, SIG_DFL);
}

int main(int argc, char* argv[]) {

	std::set_terminate(my_terminate_handler);
	signal(SIGABRT, &handle_aborts);
	signal(SIGSEGV, &handle_aborts);
	signal(SIGTERM, &handle_aborts);
	signal(SIGFPE, &handle_aborts);

	Window window("Easy Differentiable Rendering", 16);

	try{
		window.mainloop();
	}catch(const std::string& msg){
		std::cout <<msg <<std::endl;
	}catch(const char* msg){
		std::cout <<msg <<std::endl;
	}

	return 0;
}
