# S2 Coursework

This README contains instructions on how to setup and run the S2 coursework project.

## Installation and Unit Tests

Build the Docker image from the root of the repository:

```bash
docker build -t s2 .
```

Start the Docker container and expose port 8888 to access the notebooks for parts a,e,f,g:

```bash
docker run -d -p 8888:8888 s2
```

- Access localhost:8888 on a web browser for the Jupyter server containing the notebooks.

To execute the unit tests of automatic differentiation, start a bash shell in the container:

```bash
docker exec -it <container_id> bash
```

Then run the unit tests:

```bash
pytest tests/
```

## Autogeneration Tools Declaration

ChatGPT was used to assist in the development of this project in the following ways:

1. Generation of plots and figures presented in the notebooks in all parts.
2. Generation of all Google-style docstrings.
