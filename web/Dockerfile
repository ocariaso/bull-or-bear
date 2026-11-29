FROM node:22-slim
WORKDIR /app/web
RUN chown node:node /app/web
USER node
COPY --chown=node:node package.json package-lock.json ./
RUN npm ci
COPY --chown=node:node . .
EXPOSE 5180
CMD ["npm", "run", "dev", "--", "--host", "0.0.0.0"]
