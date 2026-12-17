# Frontend container: static files served by nginx + reverse proxy to backend.
FROM nginx:1.27-alpine

# Nginx config (serves static + proxies /predict,/health,/docs to backend)
COPY frontend/nginx.conf /etc/nginx/conf.d/default.conf

# Static frontend assets only
COPY frontend/index.html /usr/share/nginx/html/index.html
COPY frontend/styles.css /usr/share/nginx/html/styles.css
COPY frontend/app.js /usr/share/nginx/html/app.js

EXPOSE 80

CMD ["nginx", "-g", "daemon off;"]
