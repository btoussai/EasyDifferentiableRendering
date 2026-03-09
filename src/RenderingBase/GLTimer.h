
#include "../opengl_loader/glad/glad.h"
#include <cstdint>
#include <list>
#include <functional>

class Query{
private:
	Query& operator=(const Query&) = delete;
	Query(const Query&) = delete;
	Query(Query&&) = delete;
	void operator=(Query&&) = delete;

	GLuint ID;
	GLenum type;
	GLsync s = {};

public:
	Query(GLenum type) : ID(0), type(type){
		glGenQueries(1, &ID);
	}

	~Query(){
		glDeleteQueries(1, &ID);
		glDeleteSync(s);
	}

	void begin(){
		glBeginQuery(type, ID);
	}

	void end(){
		glEndQuery(type);
		s = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
	}

	/**
	 * Only if the query is GL_TIMESTAMP
	 */
	void queryCounter(){
		glQueryCounter(ID, type);
		s = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
	}

	bool resultAvailable(){
		return glClientWaitSync(s, GL_SYNC_FLUSH_COMMANDS_BIT, 0) == GL_ALREADY_SIGNALED;
	}

	bool getResultNoWait(int64_t& res){
		if(!resultAvailable()){
			return false;
		}

		GLint status = GL_FALSE;
		glGetQueryObjectiv(ID, GL_QUERY_RESULT_AVAILABLE, &status);

		if(status == GL_TRUE){
		}
		glGetQueryObjecti64v(ID, GL_QUERY_RESULT, &res);
		return true;
	}

	void getResult(int64_t& res){
		glGetQueryObjecti64v(ID, GL_QUERY_RESULT, &res);
	}
};

class QueryBuffer{
private:
	QueryBuffer& operator=(const QueryBuffer&) = delete;
	QueryBuffer(const QueryBuffer&) = delete;


	GLenum type;
	std::list<Query> buffer;
	int64_t lastResult = 0;
	int max_size;
public:
	QueryBuffer(QueryBuffer&&) = default;
	QueryBuffer& operator=(QueryBuffer&&) = default;

	QueryBuffer(GLenum type, int max_size = 10) : type(type), max_size(max_size){

	};
	~QueryBuffer() = default;
	Query& push_back(){
		if(size() > max_size){
			buffer.pop_front();
		}
		return buffer.emplace_back(type);
	}
	Query* last(){
		if(buffer.size() > 0){
			return &buffer.back();
		}
		return nullptr;
	}
	void scoped_commands(const std::function<void(void)>& f){
		Query& q = push_back();
		q.begin();
		f();
		q.end();
	};

	int size() const{
		return buffer.size();
	}
	bool resultAvailable(){
		if(size() > 0){
			return buffer.front().resultAvailable();
		}
		return false;
	}
	int64_t getLastResult(bool update=true) {
		if(update){
			while(getResultAndPopFrontIfAvailable(lastResult));
		}
		return lastResult;
	}
	bool getResultAndPopFrontIfAvailable(int64_t& res){
		if(buffer.empty()){
			return false;
		}
		if(buffer.front().getResultNoWait(res)){
			buffer.pop_front();
			lastResult = res;
			return true;
		}
		return false;
	}
};

class GLStopWatch{
private:
	QueryBuffer starts = QueryBuffer(GL_TIMESTAMP);
	QueryBuffer ends = QueryBuffer(GL_TIMESTAMP);

	GLStopWatch& operator=(const GLStopWatch&) = delete;
	GLStopWatch(const GLStopWatch&) = delete;
	GLStopWatch(GLStopWatch&&) = delete;
	void operator=(GLStopWatch&&) = delete;
public:
	GLStopWatch() = default;
	~GLStopWatch() = default;

	void start(){
		Query& q = starts.push_back();
		q.queryCounter();
	}

	void end(){
		Query& q = ends.push_back();
		q.queryCounter();
	}

	int64_t getDelta(){
		if(starts.resultAvailable() && ends.resultAvailable()){
			return ends.getLastResult(true) - starts.getLastResult(true);
		}
		return ends.getLastResult(false) - starts.getLastResult(false);
	}
};